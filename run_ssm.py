#!/usr/bin/env python3
"""Train MISCH-MASCH-SSM on one or several CMIP6 ESMs and emulate the test
scenario for each of them.

    python run_ssm.py                                  # train + emulate
    python run_ssm.py --models ACCESS-ESM1-5           # single ESM
    python run_ssm.py --esm-mode onehot                # fallback ESM conditioning
    python run_ssm.py --skip-train                     # reuse best.pt, emulate only
    python run_ssm.py --skip-train --context-start-year 50
                      # start every emulation 50 years into the run (context =
                      # years 31..49), e.g. to test 1900 instead of 1850
    python run_ssm.py --init-from .../best_phase1.pt --start-phase 2
                      # run only the rollout fine-tuning phase
    python run_ssm.py --models CanESM5,ACCESS-ESM1-5,MPI-ESM1-2-LR,MIROC6 \
                      --holdout-models IPSL-CM6A-LR
                      # train on 4 ESMs, emulate the 5th from its context only
                      # (needs esm_mode "context", the default)

``misch_masch/ssm/config.py`` is the single source of truth; every flag below
defaults to ``None`` and only overrides its config field when passed.

Outputs
-------
    <out-root>/models/<run-name>/best.pt          checkpoint used for inference
                                                  (phase 2: lowest ROLLOUT val loss)
    <out-root>/models/<run-name>/best_phase1.pt   best teacher-forcing checkpoint
    <out-root>/models/<run-name>/last.pt
    <out-root>/models/<run-name>/config.json
    <out-root>/models/<run-name>/esm_ids.json     {model name: esm id}
    <out-root>/models/<run-name>/test_data/<scen>_<MODEL>_emulated.npy
          object array of (1 + n_tas + n_pr, T) arrays, SAME layout and length
          as the reference. Years < emulated_from_year are the real context
          (copied from the reference), later years are emulated.
    <out-root>/models/<run-name>/test_data/<scen>_<MODEL>_reference.npy
    <out-root>/models/<run-name>/test_data/metadata.json

Run ``infer_ssm.py --run-name <run-name>`` afterwards for the notebook data.
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import os
import time
from typing import Dict, List, Sequence

import numpy as np
import torch

from misch_masch.ssm import SSMConfig, SSMSampler, train_ssm
from misch_masch.ssm.config import SSMDataConfig, SSMModelConfig, SSMTrainConfig

MODELS = [
    "CanESM5",
    "ACCESS-ESM1-5",
    "MPI-ESM1-2-LR",
    "MIROC6",
    "IPSL-CM6A-LR",
]
MODEL_ROOT = "/projects/icigroup/CMIP6/cmip6-ng-inc-oceans"

TRAIN_SCENARIOS = [
    "flat10-from-025",
    "flat10-zec-from-025",
    "flat10-cdr-from-025",
    "ssp245",
    "esm-1pct-brch-1000pgc-from-025",
    "esm-1pct-brch-750PgC",
    "esm-1pct-brch-2000PgC",
    "ssp534-over",
    "ssp585",
    "ssp370",
    "ssp460",
    "1pctco2",
]
TEST_SCENARIOS = ["ssp126"]          # held out of training (ssp245 trains instead)

#: sampling-weight multipliers for training scenarios (fnmatch patterns): the
#: overshoot / zero-emission / branch runs carry the path-dependence signal.
SCENARIO_WEIGHTS = "flat10-cdr*=2,flat10-zec*=2,ssp534-over=2,esm-1pct-brch*=2"


def _bool(x: str) -> bool:
    if x.lower() in ("1", "true", "yes", "on"):
        return True
    if x.lower() in ("0", "false", "no", "off"):
        return False
    raise argparse.ArgumentTypeError(f"expected true/false, got {x!r}")


def _tuple(x: str):
    return tuple(t.strip() for t in x.split(",") if t.strip())


def parse_weights(spec: str):
    out = []
    for part in (spec or "").split(","):
        if part.strip():
            pat, w = part.split("=")
            out.append((pat.strip(), float(w)))
    return out


def scenario_weights(groups, spec: str):
    """Per-simulation weight from 'pattern=w,...' matched on the scenario part
    of '<model>/<scenario>' group labels (first matching pattern wins)."""
    rules = parse_weights(spec)
    w = []
    for g in groups:
        sc = g.split("/", 1)[-1]
        w.append(next((v for pat, v in rules if fnmatch.fnmatch(sc, pat)), 1.0))
    return w


# --------------------------------------------------------------------------
# loading (same conventions as the multi-model driver)
# --------------------------------------------------------------------------


def _as_array_list(obj) -> List[np.ndarray]:
    if isinstance(obj, np.ndarray):
        if obj.dtype == object:
            return [np.asarray(a) for a in obj.ravel()]
        if obj.ndim == 3:
            return [obj[i] for i in range(obj.shape[0])]
        if obj.ndim == 2:
            return [obj]
    if isinstance(obj, dict):
        out: List[np.ndarray] = []
        for v in obj.values():
            out.extend(_as_array_list(v))
        return out
    if isinstance(obj, (list, tuple)):
        if obj and all(isinstance(a, np.ndarray) and a.ndim == 2 for a in obj):
            return [np.asarray(a) for a in obj]
        out = []
        for el in obj:
            try:
                out.extend(_as_array_list(el))
            except TypeError:
                continue
        if out:
            return out
    raise TypeError(f"cannot interpret load_scenarios output of type {type(obj)}")


def _trim_to_whole_years(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=np.float32)
    T = a.shape[1]
    return a[:, : T - T % 12] if T % 12 else a


def load_one(model: str, scenario: str, model_root: str, min_months: int,
             max_members: int | None) -> List[np.ndarray]:
    from emuvaluate.data_preparation import load_scenarios
    t0 = time.time()
    try:
        raw = load_scenarios(
            model=model, indicators=["tas", "pr"], scenarios=[scenario],
            model_path=os.path.join(model_root, model),
            pattern_scaling_residuals=False, ramp_down_corrected_ps=False,
            monthly_flag=True, use_smoothing=False, train_pattern_scaling_name=None,
        )
    except Exception as e:                    # noqa: BLE001
        print(f"[warn] {model}/{scenario}: skipping ({type(e).__name__}: {e})", flush=True)
        return []
    arrs = [_trim_to_whole_years(a) for a in _as_array_list(raw)]
    short = sum(1 for a in arrs if a.shape[1] < min_months)
    arrs = [a for a in arrs if a.shape[1] >= min_months]
    if short:
        print(f"[warn] {model}/{scenario}: dropped {short} member(s) shorter than "
              f"{min_months} months", flush=True)
    if max_members is not None and len(arrs) > max_members:
        arrs = arrs[:max_members]
    if arrs:
        print(f"[load] {model:<16s} {scenario:<32s} {len(arrs):>3d} members, "
              f"T = {sorted({a.shape[1] for a in arrs})}  ({time.time() - t0:.1f}s)",
              flush=True)
    return arrs


def load_multi(models, scenarios, model_root, esm_index, min_months, max_members):
    sims, groups, esm_ids, strata = [], [], [], []
    for model in dict.fromkeys(models):
        n0 = len(sims)
        for sc in dict.fromkeys(scenarios):
            arrs = load_one(model, sc, model_root, min_months, max_members)
            sims.extend(arrs)
            groups.extend([f"{model}/{sc}"] * len(arrs))
            esm_ids.extend([esm_index[model]] * len(arrs))
            strata.extend([model] * len(arrs))
        if len(sims) == n0:
            raise RuntimeError(f"'{model}' yielded no simulations -- check "
                               f"{os.path.join(model_root, model)}")
    nbytes = sum(a.nbytes for a in sims)
    print(f"[load] {len(sims)} simulations, {nbytes / 2**30:.2f} GiB raw", flush=True)
    return sims, groups, esm_ids, strata


def verify_layout(sims: Sequence[np.ndarray], cfg: SSMConfig, label: str = "") -> None:
    d = cfg.data
    tag = f" [{label}]" if label else ""
    if any(a.shape[0] != d.n_rows for a in sims):
        raise ValueError(f"expected {d.n_rows} rows (1 GMT + {d.n_tas} tas + "
                         f"{d.n_pr} pr){tag}; fix data.n_tas / data.n_pr")
    scale = np.maximum(np.mean([np.abs(a[1:]).mean(axis=1) for a in sims[:5]], 0), 1e-30)
    drop = int(np.argmax(np.log10(scale[:-1]) - np.log10(scale[1:]))) + 1
    if drop != d.n_tas:
        print(f"[warn]{tag} largest magnitude break after row {drop}, but "
              f"data.n_tas = {d.n_tas}. Verify the tas/pr split.")


def save_object_list(path: str, arrays: Sequence[np.ndarray]) -> None:
    obj = np.empty(len(arrays), dtype=object)
    for i, a in enumerate(arrays):
        obj[i] = np.asarray(a)
    np.save(path, obj, allow_pickle=True)


# --------------------------------------------------------------------------
# config
# --------------------------------------------------------------------------

OVERRIDES = [
    # (flag, section, field, type)
    ("ctx-years", "data", "ctx_years", int),
    ("max-target-years", "data", "max_target_years", int),
    ("n-dit-targets", "data", "n_dit_targets", int),
    ("p-sim-start", "data", "p_sim_start", float),
    ("rnn-input-noise", "data", "rnn_input_noise", float),
    ("esm-ctx-years", "data", "esm_ctx_years", int),
    ("p-esm-ctx-other", "data", "p_esm_ctx_other", float),
    ("esm-id-loss-weight", "train", "esm_id_loss_weight", float),
    ("esm-kl-weight", "train", "esm_kl_weight", float),
    ("esm-np-kl-weight", "train", "esm_np_kl_weight", float),
    ("forced-loss-weight", "train", "forced_loss_weight", float),
    ("state-loss-weight", "train", "state_loss_weight", float),
    ("bptt-years", "train", "bptt_years", int),
    ("val-fraction", "data", "val_fraction", float),
    ("forcing-features", "data", "forcing_features", _tuple),
    ("features-from-record-start", "data", "features_from_record_start", _bool),
    ("p-short-prefix", "data", "p_short_prefix", float),
    ("min-prefix-years", "data", "min_prefix_years", int),
    ("prefix-noise", "data", "prefix_noise", float),
    ("p-truncate-history", "data", "p_truncate_history", float),
    ("history-ramp-years", "data", "history_ramp_years", int),
    ("esm-chunk-local-features", "data", "esm_chunk_local_features", _bool),
    ("seed", "data", "seed", int),
    ("rnn-type", "model", "rnn_type", str),
    ("esm-mode", "model", "esm_mode", str),
    ("d-hidden", "model", "d_hidden", int),
    ("d-model", "model", "d_model", int),
    ("depth", "model", "depth", int),
    ("n-heads", "model", "n_heads", int),
    ("dropout", "model", "dropout", float),
    ("latent-mode", "model", "dit_latent_mode", str),
    ("d-year", "model", "d_year", int),
    ("d-esm", "model", "d_esm", int),
    ("esm-latent", "model", "esm_latent", str),
    ("esm-prior", "model", "esm_prior", str),
    ("forced-head", "model", "forced_head", _bool),
    ("residual-diffusion", "model", "residual_diffusion", _bool),
    ("state-estimator", "model", "state_estimator", _bool),
    ("sample-steps", "diffusion", "sample_steps", int),
    ("device", "train", "device", str),
    ("batch-size", "train", "batch_size", int),
    ("max-steps", "train", "max_steps", int),
    ("lr", "train", "lr", float),
    ("warmup-steps", "train", "warmup_steps", int),
    ("rollout-steps", "train", "rollout_steps", int),
    ("rollout-lr", "train", "rollout_lr", float),
    ("rollout-prob", "train", "rollout_prob", float),
    ("rollout-years", "train", "rollout_years", int),
    ("rollout-max-warm-years", "train", "rollout_max_warm_years", int),
    ("rollout-sample-steps", "train", "rollout_sample_steps", int),
    ("rollout-dit-context", "train", "rollout_dit_context", str),
    ("val-every", "train", "val_every", int),
    ("val-batches", "train", "val_batches", int),
    ("ckpt-every", "train", "ckpt_every", int),
    ("early-stop-patience", "train", "early_stop_patience", int),
    ("num-workers", "train", "num_workers", int),
    ("init-from", "train", "init_from", str),
    ("start-phase", "train", "start_phase", int),
]


def build_config(args, n_models: int) -> SSMConfig:
    cfg = SSMConfig()
    for flag, sec, name, _ in OVERRIDES:
        v = getattr(args, flag.replace("-", "_"))
        if v is not None:
            setattr(getattr(cfg, sec), name, v)
    if args.no_amp:
        cfg.train.amp = False
    if args.no_esm_balance:
        cfg.train.balance_esms = False
    cfg.model.n_esm = max(n_models, 1)
    cfg.train.out_dir = os.path.join(args.out_root, "models", args.run_name)
    return cfg.finalize()


def check_device(cfg: SSMConfig, allow_cpu: bool) -> None:
    avail = torch.cuda.is_available()
    print(f"[env] torch {torch.__version__}  cuda_available={avail}")
    if avail:
        print(f"[env] device: {torch.cuda.get_device_name(0)}  "
              f"bf16_supported={torch.cuda.is_bf16_supported()}")
        if cfg.train.amp and not torch.cuda.is_bf16_supported():
            print("[warn] bf16 autocast enabled but unsupported -- pass --no-amp")
    if cfg.train.device.startswith("cuda") and not avail:
        if not allow_cpu:
            raise SystemExit("[fatal] train.device is 'cuda' but no GPU is visible; "
                             "pass --allow-cpu to override")
        print("[warn] no GPU visible, continuing on CPU (--allow-cpu)")


# --------------------------------------------------------------------------


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--models", default=None,
                   help=f"comma-separated ESMs (default: {','.join(MODELS)})")
    p.add_argument("--holdout-models", default="",
                   help="comma-separated ESMs NOT used in training but emulated "
                        "from their own context (unseen-ESM test; esm_mode context)")
    p.add_argument("--train-scenarios", default=None,
                   help=f"comma-separated (default: {','.join(TRAIN_SCENARIOS)})")
    p.add_argument("--test-scenarios", default=None,
                   help=f"comma-separated (default: {','.join(TEST_SCENARIOS)})")
    p.add_argument("--scenario-weights", default=SCENARIO_WEIGHTS,
                   help="training sampling-weight multipliers, 'pattern=w,...' "
                        f"(default: {SCENARIO_WEIGHTS}; '' = uniform)")
    p.add_argument("--warm-start-scenarios", default="",
                   help="'pattern,...' of training scenarios that do NOT start from "
                        "equilibrium and do not include their history (e.g. branch "
                        "runs starting from a warm state). Their slow states are "
                        "always estimated, and they do not supervise the estimator.")
    p.add_argument("--slow-state", default="history", choices=["history", "estimate", "naive"],
                   help="slow states for the test emulations: from the run's own GMT "
                        "history, or estimated from the context only")
    p.add_argument("--model-root", default=MODEL_ROOT)
    p.add_argument("--out-root", default="/hdrive/all_users/schwind/MischMasch")
    p.add_argument("--run-name", default="ssm")
    p.add_argument("--max-members-per-scenario", type=int, default=None,
                   help="cap on members per (model, scenario) for TRAINING")
    p.add_argument("--max-test-members", type=int, default=None,
                   help="cap on test-scenario members emulated per model")

    g = p.add_argument_group("config overrides (default: misch_masch/ssm/config.py)")
    defaults = dict(data=SSMDataConfig(), model=SSMModelConfig(), train=SSMTrainConfig())
    for flag, sec, name, typ in OVERRIDES:
        dflt = getattr(defaults[sec], name, None) if sec in defaults else None
        g.add_argument(f"--{flag}", type=typ, default=None,
                       help=f"config: {dflt}" if dflt is not None else None)
    g.add_argument("--no-amp", action="store_true")
    g.add_argument("--no-esm-balance", action="store_true")

    r = p.add_argument_group("run options")
    r.add_argument("--skip-train", action="store_true")
    r.add_argument("--allow-cpu", action="store_true")
    r.add_argument("--members-per-gmt", type=int, default=5)
    r.add_argument("--context-start-year", type=int, default=None,
                   help="first EMULATED year (index into each test simulation); "
                        "the ctx_years years before it are the real context. "
                        "Default: ctx_years, i.e. context = the first years of the run")
    r.add_argument("--no-ema", action="store_true")
    r.add_argument("--checkpoint", default=None)
    r.add_argument("--use-last", action="store_true")
    args = p.parse_args()

    split = lambda x: [m.strip() for m in x.split(",") if m.strip()]  # noqa: E731
    holdout = split(args.holdout_models)
    models = [m for m in (split(args.models) if args.models else list(MODELS))
              if m not in holdout]
    train_scen = split(args.train_scenarios) if args.train_scenarios else TRAIN_SCENARIOS
    test_scen = split(args.test_scenarios) if args.test_scenarios else TEST_SCENARIOS
    esm_index: Dict[str, int] = {m: i for i, m in enumerate(models)}
    cfg = build_config(args, len(models))
    model_dir = cfg.train.out_dir
    test_dir = os.path.join(args.out_root, "models", args.run_name, "test_data")
    os.makedirs(model_dir, exist_ok=True)
    os.makedirs(test_dir, exist_ok=True)
    best_path, last_path = (os.path.join(model_dir, f) for f in ("best.pt", "last.pt"))

    print("\n=== configuration " + "=" * 44)
    check_device(cfg, args.allow_cpu)
    print(cfg.summary())
    print(f"  models      : {models}" + (f"   held out: {holdout}" if holdout else ""))
    if holdout and cfg.model.esm_mode != "context":
        raise SystemExit("[fatal] --holdout-models needs --esm-mode context (a one-hot "
                         "embedding has no entry for an unseen ESM)")
    min_months = 12 * (max(cfg.data.ctx_years, cfg.data.esm_ctx_years) + 1)

    if not args.skip_train:
        with open(os.path.join(model_dir, "esm_ids.json"), "w") as f:
            json.dump(esm_index, f, indent=2)
        print("\n=== loading training scenarios " + "=" * 32)
        sims, groups, esm_ids, strata = load_multi(
            models, train_scen, args.model_root, esm_index, min_months,
            args.max_members_per_scenario)
        verify_layout(sims, cfg)
        print("\n=== training " + "=" * 49)
        sw = scenario_weights(groups, args.scenario_weights)
        if any(w != 1.0 for w in sw):
            up = sorted({g.split("/", 1)[-1] for g, w in zip(groups, sw) if w != 1.0})
            print(f"[data] up-weighted scenarios: {up}")
        warm = [p_.strip() for p_ in args.warm_start_scenarios.split(",") if p_.strip()]
        known = [not any(fnmatch.fnmatch(g.split("/", 1)[-1], p_) for p_ in warm)
                 for g in groups]
        if not all(known):
            print(f"[data] warm-start runs (history unknown): "
                  f"{sorted({g for g, k in zip(groups, known) if not k})}")
        out = train_ssm(sims, cfg, groups=groups, esm_ids=esm_ids, strata=strata,
                        esm_names={i: m for m, i in esm_index.items()}, sim_weights=sw,
                        known_history=known)
        del sims
        if out["best_val"] is not None:
            print(f"[train] best val {out['best_val']:.4f} at step {out['best_step']}")

    ckpt = args.checkpoint or (last_path if args.use_last or not os.path.exists(best_path)
                               else best_path)
    if not os.path.exists(ckpt):
        raise SystemExit(f"[fatal] checkpoint {ckpt} does not exist")
    print(f"\n[checkpoint] emulating from {ckpt}")
    sampler = SSMSampler.from_checkpoint(ckpt, device=cfg.train.device,
                                         use_ema=not args.no_ema)
    scfg = sampler.cfg
    ctx = scfg.data.ctx_years
    first = max(ctx, scfg.data.esm_ctx_years if scfg.model.esm_mode != "none" else 0)
    start_year = first if args.context_start_year is None else args.context_start_year
    needs_id = scfg.model.esm_mode in ("onehot", "both")
    ck_names = sampler.esm_names or {i: m for m, i in esm_index.items()}
    ck_index = {v: k for k, v in ck_names.items()}

    meta = []
    t0 = time.time()
    for model in models + holdout:
        if model in holdout:
            print(f"[emulate] {model} is held out: ESM embedding from its context only")
        if needs_id and model not in ck_index:
            print(f"[warn] {model} has no ESM id in this checkpoint "
                  f"(esm_mode={scfg.model.esm_mode}); skipping")
            continue
        esm_id = ck_index.get(model)
        for sc in test_scen:
            test_sims = load_one(model, sc, args.model_root,
                                 12 * (start_year + 1), args.max_test_members)
            if not test_sims:
                continue
            verify_layout(test_sims, scfg, f"{model}/{sc}")
            emulated = []
            for i, sim in enumerate(test_sims):
                seed = scfg.data.seed * 1000 + 17 * i + (esm_id or 0)
                print(f"[emulate] {model} {sc} member {i + 1}/{len(test_sims)} "
                      f"({sim.shape[1] // 12} yr, emulating from year {start_year}) "
                      f"x {args.members_per_gmt}", flush=True)
                ens = sampler.emulate_sim(sim, start_year=start_year,
                                          n_members=args.members_per_gmt,
                                          esm_id=esm_id, seed=seed, progress=False,
                                          slow_state=args.slow_state)
                for m in range(ens.shape[0]):
                    arr = np.array(sim, dtype=np.float32, copy=True)
                    arr[1:, 12 * start_year :] = ens[m]
                    emulated.append(arr)
                    meta.append(dict(model=model, esm_id=esm_id, scenario=sc,
                                     held_out=model in holdout,
                                     source_member=i, emulated_member=m, seed=seed,
                                     n_months=int(sim.shape[1]),
                                     emulated_from_year=start_year,
                                     context_years=[start_year - ctx, start_year]))
            tag = f"{sc}_{model}"
            save_object_list(os.path.join(test_dir, f"{tag}_emulated.npy"), emulated)
            save_object_list(os.path.join(test_dir, f"{tag}_reference.npy"), test_sims)
            print(f"[emulate] {tag}: {len(emulated)} arrays", flush=True)
    print(f"[emulate] done in {time.time() - t0:.1f}s")

    with open(os.path.join(test_dir, "metadata.json"), "w") as f:
        json.dump(dict(models=models, holdout_models=holdout,
                       train_scenarios=train_scen, test_scenarios=test_scen,
                       checkpoint=ckpt,
                       used_ema=not args.no_ema, emulated_from_year=start_year,
                       note="years < emulated_from_year are REAL (context/copied)",
                       arrays=meta, config=scfg.to_dict()), f, indent=2)
    print(f"[done] test data -> {test_dir}")


if __name__ == "__main__":
    main()
