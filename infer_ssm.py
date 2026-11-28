#!/usr/bin/env python3
"""Run every emulation the inference notebook needs and save the results, so
the notebook (``notebooks/ssm_inference.ipynb``) only reads and plots.

    python infer_ssm.py --run-name ssm_5esm                     # after run_ssm.py
    python infer_ssm.py --run-name ssm_5esm --scenario ssp126 --n-members 20
    python infer_ssm.py --checkpoint /path/best.pt --out-dir /path/inference

For every ESM (the checkpoint's ESMs plus ``--holdout-models``) it writes
``<out-dir>/<scenario>_<MODEL>.npz`` containing

    sim            (1+C, T)        the ESM member whose GMT drives the emulation
    ref            (R, C, T)       reference ESM members (tas+pr rows), cut to T
    emu            (N, C, T)       emulated members; years < start are the real
                                   context copied from ``sim``
    start, ctx_years, esm_ctx_years, held_out, esm_id (-1 = none), seconds
    robust_starts  (S,)            start years of the robustness test
    robust_annual  (S, Nr, C, Y)   annual means of those emulations (NaN before
                                   their start year)

and, once, ``<out-dir>/embeddings_<emb-scenario>.npz`` (context-encoder
embedding of every esm_ctx_years chunk of a few runs per ESM, with labels)
plus ``<out-dir>/meta.json`` (settings, config, identity-head predictions).
"""

from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch

from misch_masch.ssm import SSMSampler
from run_ssm import MODEL_ROOT, load_one


def annual(x: np.ndarray) -> np.ndarray:
    return x.reshape(*x.shape[:-1], x.shape[-1] // 12, 12).mean(-1)


def parse_starts(txt: str):
    out = []
    for t in txt.split(","):
        t = t.strip().lower()
        if t:
            out.append(None if t in ("none", "first") else int(t))
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out-root", default="/hdrive/all_users/schwind/MischMasch")
    p.add_argument("--run-name", default="ssm")
    p.add_argument("--checkpoint", default=None,
                   help="default: <out-root>/models/<run-name>/best.pt")
    p.add_argument("--out-dir", default=None,
                   help="default: <out-root>/models/<run-name>/inference")
    p.add_argument("--model-root", default=MODEL_ROOT)
    p.add_argument("--models", default=None,
                   help="comma-separated ESMs to emulate (default: the checkpoint's ESMs)")
    p.add_argument("--holdout-models", default="",
                   help="extra ESMs not seen in training (emulated from context only)")
    p.add_argument("--scenario", default="ssp126")
    p.add_argument("--member", type=int, default=0,
                   help="which ESM member's GMT drives the emulation")
    p.add_argument("--n-members", type=int, default=10)
    p.add_argument("--start-year", type=int, default=None,
                   help="first emulated year (default: as early as the context allows)")
    p.add_argument("--start-years", default="none,50,100",
                   help="robustness test start years ('none' = earliest)")
    p.add_argument("--robust-members", type=int, default=4)
    p.add_argument("--max-ref-members", type=int, default=20)
    p.add_argument("--steps", type=int, default=None, help="DDIM steps (default: checkpoint)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--emb-models", default=None,
                   help="ESMs for the embedding plot (default: --models + holdouts)")
    p.add_argument("--emb-scenario", default=None, help="default: --scenario")
    p.add_argument("--emb-max-runs", type=int, default=3)
    p.add_argument("--device", default="cuda")
    p.add_argument("--no-ema", action="store_true")
    args = p.parse_args()

    split = lambda x: [m.strip() for m in (x or "").split(",") if m.strip()]  # noqa: E731
    model_dir = os.path.join(args.out_root, "models", args.run_name)
    ckpt = args.checkpoint or os.path.join(model_dir, "best.pt")
    out_dir = args.out_dir or os.path.join(model_dir, "inference")
    os.makedirs(out_dir, exist_ok=True)

    dev = args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu"
    s = SSMSampler.from_checkpoint(ckpt, device=dev, use_ema=not args.no_ema)
    cfg = s.cfg
    print(f"[infer] checkpoint {ckpt} on {dev}")
    print(cfg.summary())
    trained = list(s.esm_names.values())
    holdout = split(args.holdout_models)
    models = split(args.models) or trained or holdout
    models = list(dict.fromkeys(models + holdout))
    emb_models = split(args.emb_models) or models
    emb_scen = args.emb_scenario or args.scenario
    print(f"[infer] ESMs: {models}  (trained on: {trained or 'n/a'})")

    first = max(cfg.data.ctx_years,
                cfg.data.esm_ctx_years if cfg.model.esm_mode != "none" else 0)
    start_default = first if args.start_year is None else args.start_year
    meta = dict(checkpoint=ckpt, scenario=args.scenario, member=args.member,
                n_members=args.n_members, steps=args.steps or cfg.diffusion.sample_steps,
                seed=args.seed, trained_esms=trained, models=models, files={},
                identity_head={}, config=cfg.to_dict())

    for model in models:
        held_out = bool(trained) and model not in trained
        if held_out and cfg.model.esm_mode != "context":
            print(f"[skip] {model}: not in the checkpoint and esm_mode="
                  f"{cfg.model.esm_mode!r} needs an id")
            continue
        esm_id = None if held_out or not trained else s.esm_id_of(model)
        refs = load_one(model, args.scenario, args.model_root, 12 * (start_default + 1),
                        args.max_ref_members)
        if len(refs) <= args.member:
            print(f"[skip] {model}/{args.scenario}: no member {args.member}")
            continue
        sim = np.asarray(refs[args.member], dtype=np.float32)
        T = sim.shape[1]
        Y = T // 12
        start = start_default
        ref = np.stack([r[1:, :T] for r in refs if r.shape[1] >= T]).astype(np.float32)
        print(f"[infer] {model}{' (HELD OUT)' if held_out else ''}: {len(refs)} refs, "
              f"{Y} yr, emulating years {start}..{Y - 1} x {args.n_members}", flush=True)

        t0 = time.time()
        ens = s.emulate_sim(sim, start_year=start, n_members=args.n_members, esm_id=esm_id,
                            steps=args.steps, seed=args.seed, progress=False)
        secs = time.time() - t0
        emu = np.repeat(sim[None, 1:], args.n_members, axis=0)
        emu[:, :, 12 * start:] = ens

        starts = []
        for st in parse_starts(args.start_years):
            st = start_default if st is None else st
            if first <= st < Y - 5 and st not in starts:
                starts.append(st)
        C = sim.shape[0] - 1
        robust = np.full((len(starts), args.robust_members, C, Y), np.nan, np.float32)
        for k, st in enumerate(starts):
            e = s.emulate_sim(sim, start_year=st, n_members=args.robust_members,
                              esm_id=esm_id, steps=args.steps, seed=args.seed + 1 + k,
                              progress=False)
            robust[k, :, :, st:] = annual(e)
        print(f"[infer]   main {secs:.0f}s, robustness starts {starts} done "
              f"({time.time() - t0:.0f}s total)", flush=True)

        fn = f"{args.scenario}_{model}.npz"
        np.savez_compressed(
            os.path.join(out_dir, fn), sim=sim, ref=ref, emu=emu.astype(np.float32),
            start=start, ctx_years=cfg.data.ctx_years, esm_ctx_years=cfg.data.esm_ctx_years,
            held_out=held_out, esm_id=-1 if esm_id is None else esm_id, seconds=secs,
            robust_starts=np.asarray(starts, dtype=int), robust_annual=robust,
            n_tas=cfg.data.n_tas, n_pr=cfg.data.n_pr)
        meta["files"][model] = fn

    # ---- ESM embeddings ------------------------------------------------------
    if s.model.ctx_encoder is not None:
        emb, lab, run_idx = [], [], []
        for model in emb_models:
            runs = load_one(model, emb_scen, args.model_root,
                            12 * cfg.data.esm_ctx_years, args.emb_max_runs)
            for j, r in enumerate(runs):
                e = s.embed(r)
                emb.append(e)
                lab += [model] * len(e)
                run_idx += [j] * len(e)
            if runs and s.model.esm_classifier is not None:
                meta["identity_head"][model] = s.predict_esm(runs[0])
        if emb:
            fn = f"embeddings_{emb_scen}.npz"
            np.savez_compressed(os.path.join(out_dir, fn), emb=np.concatenate(emb),
                                label=np.asarray(lab), run=np.asarray(run_idx),
                                trained=np.asarray(trained))
            meta["files"]["embeddings"] = fn
            print(f"[infer] embeddings of {len(lab)} chunks -> {fn}")
    else:
        print(f"[infer] esm_mode={cfg.model.esm_mode!r}: no context encoder, no embeddings")

    with open(os.path.join(out_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"[done] inference results -> {out_dir}")


if __name__ == "__main__":
    main()
