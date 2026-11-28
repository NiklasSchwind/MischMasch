"""Training for MISCH-MASCH-SSM.

Phase 1 -- teacher forcing (cheap, parallel over DiT targets)
    A random segment (random start, random length) is unrolled through the
    RNN reading the *real* previous years (plus small input noise); the DiT
    infilling loss is evaluated on ``n_dit_targets`` random years of it. The
    gradient of every DiT target flows back through the whole RNN unroll.

Phase 2 -- rollout fine-tuning (closes the train/inference gap)
    Starts from the best phase-1 weights. With probability ``rollout_prob`` a
    batch is a rollout batch: after the real context (+ a random number of
    teacher-forced warm-up years) the model generates ``rollout_years`` years
    itself (few-step DDIM, no gradient through the sampler), the RNN reads
    those *generated* years, and the loss is the infilling loss of the next
    real year. The gradient flows through all RNN steps, so the recurrent
    state learns to stay on track when fed its own samples -- exactly what
    happens over a 250-year emulation. Checkpoint selection in phase 2 uses
    the rollout validation loss.

Checkpointing and guards mirror ``misch_masch/train.py``: EMA, ``best.pt`` on
every validation improvement, early stopping, spike abort, non-finite
gradient skipping, atomic writes.
"""

from __future__ import annotations

import math
import os
import shutil
import time
from typing import Dict, Hashable, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset, WeightedRandomSampler

from ..data import Normalizer
from ..diffusion import Diffusion
from ..train import EMA
from .config import SSMConfig
from .data import SegmentDataset, check_sims, collate_segments
from .model import (MischMaschSSM, build_ssm, infill_loss, sample_year,
                    years_to_window)


# --------------------------------------------------------------------------
# splitting / sampling
# --------------------------------------------------------------------------


def stratified_group_split(
    n_sims: int,
    groups: Optional[Sequence[Hashable]] = None,
    val_fraction: float = 0.15,
    seed: int = 0,
    strata: Optional[Sequence[Hashable]] = None,
) -> Tuple[List[int], List[int]]:
    """Split simulations (never segments) into train/val by group.

    ``groups``: e.g. ``"<model>/<scenario>"`` -- members of one group always
    land on the same side. ``strata``: e.g. the ESM -- ``val_fraction`` of the
    groups is held out *within each* stratum, so no ESM ends up without
    validation data.
    """
    groups = list(range(n_sims)) if groups is None else list(groups)
    assert len(groups) == n_sims
    rng = np.random.default_rng(seed)

    def pick(cands):
        if val_fraction <= 0 or not cands:
            return set()
        uniq = sorted(set(cands), key=str)
        if len(uniq) < 2:
            return set()
        n_val = max(1, int(round(val_fraction * len(uniq))))
        return {uniq[j] for j in rng.permutation(len(uniq))[:n_val]}

    if strata is None:
        val = pick(groups)
    else:
        strata = list(strata)
        val = set()
        for s in sorted(set(strata), key=str):
            val |= pick([g for g, s_ in zip(groups, strata) if s_ == s])
    tr = [i for i, g in enumerate(groups) if g not in val]
    va = [i for i, g in enumerate(groups) if g in val]
    return tr, va


def _sim_weights(ds: SegmentDataset, cfg: SSMConfig, balance: bool) -> np.ndarray:
    """Per-simulation sampling weight: proportional to the number of distinct
    segment positions, normalised within each ESM if ``balance``."""
    if ds.fixed_years is not None:
        w = np.array([ds.n_years(s) - ds.fixed_years + 1 for s in range(ds.n_sims)], float)
    else:
        w = np.array([ds.n_years(s) - cfg.data.ctx_years for s in range(ds.n_sims)], float)
    w = np.maximum(w, 1.0)
    if balance:
        esm = np.asarray(ds.esm)
        for e in np.unique(esm):
            w[esm == e] /= w[esm == e].sum()
    return w / w.sum()


def make_train_loader(ds: SegmentDataset, cfg: SSMConfig, device) -> DataLoader:
    w_sim = _sim_weights(ds, cfg, cfg.train.balance_esms)
    w = torch.as_tensor(np.tile(w_sim, ds.seg_per_sim), dtype=torch.double)
    sampler = WeightedRandomSampler(w, num_samples=len(ds), replacement=True)
    nw = cfg.train.num_workers
    return DataLoader(
        ds, batch_size=cfg.train.batch_size, sampler=sampler, drop_last=True,
        num_workers=nw, collate_fn=collate_segments,
        pin_memory=(device.type == "cuda"), persistent_workers=nw > 0,
    )


def make_val_loaders(ds: SegmentDataset, cfg: SSMConfig, salt: int = 0) -> Dict[int, DataLoader]:
    """One FIXED random subset of segments per ESM (balanced reporting)."""
    esm_of_item = np.asarray([ds.esm[ds.sim_of(i)] for i in range(len(ds))])
    present = sorted(set(esm_of_item.tolist()))
    k = max(1, cfg.train.val_batches // max(len(present), 1)) * cfg.train.batch_size
    rng = np.random.default_rng(cfg.data.seed + 777 + salt)
    out = {}
    for e in present:
        pool = np.flatnonzero(esm_of_item == e)
        idx = rng.permutation(pool)[: min(k, pool.size)].tolist()
        out[e] = DataLoader(Subset(ds, idx), batch_size=cfg.train.batch_size,
                            shuffle=False, num_workers=0, collate_fn=collate_segments)
    return out


def _cycle(loader):
    while True:
        for b in loader:
            yield b


def _to_device(batch: dict, device) -> dict:
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}


# --------------------------------------------------------------------------
# losses
# --------------------------------------------------------------------------


def _rand(shape, device, generator):
    return torch.rand(shape, device=device, generator=generator)


def _noisy_input(y: torch.Tensor, cfg: SSMConfig, train: bool, generator=None) -> torch.Tensor:
    s = cfg.data.rnn_input_noise
    if not train or s <= 0:
        return y
    B = y.shape[0]
    sig = _rand((B,), y.device, generator) * s
    return y + torch.randn(y.shape, device=y.device, generator=generator) * sig.view(B, 1, 1, 1)


def _esm(model: MischMaschSSM, batch: dict, cfg: SSMConfig):
    """ESM embedding from the batch's ESM-context chunk, plus the auxiliary
    ESM-identity cross-entropy on its context-encoder part."""
    e, e_ctx = model.esm_embedding(batch["y_esm"], batch["f_esm"], batch.get("esm_id"),
                                   return_ctx=True)
    aux = None
    if (e_ctx is not None and model.esm_classifier is not None
            and "esm_id" in batch and cfg.train.esm_id_loss_weight > 0):
        logits = model.esm_classifier(e_ctx).float()
        aux = dict(ce=F.cross_entropy(logits, batch["esm_id"]),
                   acc=(logits.argmax(-1) == batch["esm_id"]).float().mean())
    return e, aux


def _pack(diff: torch.Tensor, aux, cfg: SSMConfig) -> dict:
    out = dict(loss=diff, diff=diff, esm_ce=None, esm_acc=None)
    if aux is not None:
        out.update(loss=diff + cfg.train.esm_id_loss_weight * aux["ce"],
                   esm_ce=aux["ce"], esm_acc=aux["acc"])
    return out


def teacher_forcing_loss(model: MischMaschSSM, diffusion: Diffusion, batch: dict,
                         cfg: SSMConfig, train: bool = True,
                         generator: Optional[torch.Generator] = None) -> dict:
    """Returns dict(loss, diff, esm_ce, esm_acc); ``loss`` is what to optimise."""
    y, f, n_valid = batch["y"], batch["f"], batch["n_valid"]
    B = y.shape[0]
    dev = y.device
    ctx, nt = cfg.data.ctx_years, cfg.data.n_dit_targets

    e, aux = _esm(model, batch, cfg)
    Fe = model.embed_forcing(f)
    H, _ = model.rnn.run(_noisy_input(y, cfg, train, generator), Fe, e)

    span = (n_valid - ctx).clamp(min=1).float()                     # (B,)
    k = ctx + (_rand((B, nt), dev, generator) * span[:, None]).long()
    k = torch.minimum(k, (n_valid - 1)[:, None])                     # (B, nt)
    idx = k[..., None] + torch.arange(-ctx, 1, device=dev)           # (B, nt, Yw)
    b = torch.arange(B, device=dev)[:, None, None]
    Yw = y[b, idx].flatten(0, 1)                                     # (B*nt, Yw, C, 12)
    Hw = H[b, idx].flatten(0, 1)                                     # (B*nt, Yw, dh)
    e_rep = e.repeat_interleave(nt, dim=0) if e is not None else None
    diff = infill_loss(model, diffusion, years_to_window(Yw), Hw, e_rep, generator)
    return _pack(diff, aux, cfg)


def rollout_loss(model: MischMaschSSM, diffusion: Diffusion, batch: dict,
                 cfg: SSMConfig, train: bool = True,
                 generator: Optional[torch.Generator] = None) -> dict:
    """Generate ``rollout_years`` years, feed them to the RNN, score the next
    real year. ``batch`` comes from a fixed-length SegmentDataset.
    Returns dict(loss, diff, esm_ce, esm_acc)."""
    t = cfg.train
    ctx, R = cfg.data.ctx_years, t.rollout_years
    y, f = batch["y"], batch["f"]
    B, Lr = y.shape[:2]
    dev = y.device
    L_min = ctx + R + 1
    Lp = L_min + int(_rand((1,), dev, generator).item() * (Lr - L_min + 1))
    Lp = min(Lp, Lr)
    y, f = y[:, :Lp], f[:, :Lp]
    T0, tgt = Lp - R - 1, Lp - 1

    e, aux = _esm(model, batch, cfg)
    Fe = model.embed_forcing(f)
    y_in = _noisy_input(y, cfg, train, generator)
    H_pref, state = model.rnn.run(y_in[:, :T0], Fe[:, :T0], e)
    Hs = list(H_pref.unbind(1))
    gen: Dict[int, torch.Tensor] = {}
    use_gen_ctx = t.rollout_dit_context == "generated"

    def ctx_years(k):
        return torch.stack([gen[j] if (use_gen_ctx and j in gen) else y[:, j]
                            for j in range(k - ctx, k)], dim=1)

    was_training = model.dit.training
    for k in range(T0, tgt + 1):
        y_prev = gen.get(k - 1, y_in[:, k - 1])
        state, h = model.rnn.step(state, y_prev, Fe[:, k], e)
        Hs.append(h)
        if k < tgt:
            model.dit.eval()
            gen[k] = sample_year(
                model, diffusion, ctx_years(k).detach(),
                torch.stack(Hs[k - ctx : k + 1], dim=1).detach(),
                e.detach() if e is not None else None,
                n_steps=t.rollout_sample_steps, eta=t.rollout_eta,
                x0_clip=cfg.diffusion.x0_clip, generator=generator,
            ).float().reshape(B, y.shape[2], 12)
            model.dit.train(was_training)

    x0 = years_to_window(torch.cat([ctx_years(tgt), y[:, tgt : tgt + 1]], dim=1))
    Hw = torch.stack(Hs[tgt - ctx : tgt + 1], dim=1)
    return _pack(infill_loss(model, diffusion, x0, Hw, e, generator), aux, cfg)


@torch.no_grad()
def validate(model, diffusion, loaders, cfg, device, kind: str = "tf", acc_out=None):
    """Deterministic validation of the DIFFUSION loss (the ESM-identity term is
    not part of the selection metric); returns (balanced mean, {esm: loss}).
    If ``acc_out`` is a dict it receives {esm: ESM-identity accuracy}."""
    model.eval()
    fn = teacher_forcing_loss if kind == "tf" else rollout_loss
    per = {}
    for esm, loader in loaders.items():
        g = torch.Generator(device=device).manual_seed(1234)
        tot, acc, n = 0.0, 0.0, 0
        for batch in loader:
            out = fn(model, diffusion, _to_device(batch, device), cfg,
                     train=False, generator=g)
            tot += out["diff"].item()
            if out["esm_acc"] is not None:
                acc += out["esm_acc"].item()
            n += 1
        per[esm] = tot / max(n, 1)
        if acc_out is not None and model.esm_classifier is not None \
                and cfg.train.esm_id_loss_weight > 0:
            acc_out[esm] = acc / max(n, 1)
    model.train()
    return (float(np.mean(list(per.values()))) if per else float("nan")), per


# --------------------------------------------------------------------------
# checkpoints
# --------------------------------------------------------------------------


def save_checkpoint(path, model, ema, normalizer, cfg, step, phase, esm_names=None,
                    extra=None):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    torch.save(dict(
        kind="mischmasch-ssm", step=step, phase=phase,
        model=model.state_dict(),
        ema=ema.state_dict() if ema is not None else None,
        normalizer=normalizer.state_dict(), config=cfg.to_dict(),
        esm_names=esm_names or {}, extra=extra or {},
    ), tmp)
    os.replace(tmp, path)


def _load_weights(path, model, ema, device):
    ck = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(ck["model"])
    if ema is not None:
        src = ck.get("ema") or ck["model"]
        ema.shadow = {k: v.detach().clone().float().to(device) for k, v in src.items()}
    return ck


def _lr(step, n_steps, warmup, base):
    if step < warmup:
        return base * (step + 1) / max(warmup, 1)
    prog = (step - warmup) / max(n_steps - warmup, 1)
    return base * (0.5 * (1 + math.cos(math.pi * min(prog, 1.0))) * 0.95 + 0.05)


# --------------------------------------------------------------------------
# main entry point
# --------------------------------------------------------------------------


def train_ssm(
    sims: Sequence[np.ndarray],
    cfg: Optional[SSMConfig] = None,
    groups: Optional[Sequence[Hashable]] = None,
    esm_ids: Optional[Sequence[int]] = None,
    strata: Optional[Sequence[Hashable]] = None,
    esm_names: Optional[Dict[int, str]] = None,
    verbose: bool = True,
) -> dict:
    """Train MISCH-MASCH-SSM on a list of ``(1 + n_tas + n_pr, T)`` arrays.

    groups    : one label per simulation for the train/val split
                (e.g. ``"<model>/<scenario>"``).
    esm_ids   : one integer per simulation (needed for esm_mode "onehot"/
                "both", used for ESM-balanced sampling and per-ESM validation
                in every mode).
    strata    : one label per simulation (normally the ESM) for a stratified
                split.
    esm_names : {esm_id: name}, stored in the checkpoint and used in logs.

    Returns dict(best_path, path, best_val, best_step, stop_reason, model,
    ema, normalizer, config).
    """
    cfg = (cfg or SSMConfig()).finalize()
    t = cfg.train
    device = torch.device(t.device if torch.cuda.is_available() or t.device == "cpu"
                          else "cpu")
    log = print if verbose else (lambda *a, **k: None)
    log(f"[device] {device}" + (" -- REQUESTED CUDA BUT RUNNING ON CPU"
                                if t.device.startswith("cuda") and device.type != "cuda"
                                else ""))
    if cfg.model.esm_mode in ("onehot", "both"):
        if esm_ids is None:
            raise ValueError(f"esm_mode={cfg.model.esm_mode!r} needs esm_ids")
        if max(esm_ids) >= cfg.model.n_esm:
            raise ValueError(f"esm id {max(esm_ids)} >= model.n_esm={cfg.model.n_esm}")
    names = {int(k): v for k, v in (esm_names or {}).items()}
    nm = lambda e: names.get(int(e), str(e))  # noqa: E731

    check_sims(sims, cfg.data, verbose=verbose)
    normalizer = Normalizer.fit(sims, cfg.data)
    tr_idx, va_idx = stratified_group_split(len(sims), groups, cfg.data.val_fraction,
                                            cfg.data.seed, strata)
    log(f"[split] {len(tr_idx)} train sims / {len(va_idx)} val sims")

    ds_tr = SegmentDataset(sims, normalizer, cfg, tr_idx, esm_ids, train=True)
    ds_va = (SegmentDataset(sims, normalizer, cfg, va_idx, esm_ids, train=False,
                            segments_per_sim=16) if va_idx else None)
    dl_tr = make_train_loader(ds_tr, cfg, device)
    dl_va = make_val_loaders(ds_va, cfg) if ds_va and ds_va.n_sims else None

    phases = [p for p in (1, 2) if p >= t.start_phase and (p == 1 or t.rollout_steps > 0)]
    dl_tr_ro = dl_va_ro = None
    if 2 in phases:
        Lr = cfg.rollout_segment_years
        ds_tr_ro = SegmentDataset(sims, normalizer, cfg, tr_idx, esm_ids, train=True,
                                  fixed_years=Lr)
        if ds_tr_ro.n_sims == 0:
            raise ValueError(f"no training simulation has the {Lr} years a rollout "
                             f"segment needs; lower train.rollout_max_warm_years")
        dl_tr_ro = make_train_loader(ds_tr_ro, cfg, device)
        if va_idx:
            ds_va_ro = SegmentDataset(sims, normalizer, cfg, va_idx, esm_ids,
                                      train=False, fixed_years=Lr, segments_per_sim=16)
            if ds_va_ro.n_sims:
                dl_va_ro = make_val_loaders(ds_va_ro, cfg, salt=1)
        log(f"[data] rollout segments: {Lr} years, from {ds_tr_ro.n_sims} train sims")
    n_years = sum(ds_tr.n_years(s) for s in range(ds_tr.n_sims))
    log(f"[data] {ds_tr.n_sims} train sims, {n_years} train years")

    model = build_ssm(cfg).to(device)
    log(f"[model] {model.n_params() / 1e6:.2f} M parameters "
        f"(rnn {sum(p.numel() for p in model.rnn.parameters()) / 1e6:.2f} M, "
        f"dit {sum(p.numel() for p in model.dit.parameters()) / 1e6:.2f} M)")
    diffusion = Diffusion(cfg.diffusion.n_train_steps, cfg.diffusion.schedule).to(device)
    ema = EMA(model, t.ema_decay)
    if t.init_from:
        _load_weights(t.init_from, model, ema, device)
        log(f"[init] weights from {t.init_from}")

    use_amp = t.amp and device.type == "cuda"
    os.makedirs(t.out_dir, exist_ok=True)
    cfg.save(os.path.join(t.out_dir, "config.json"))
    last_path = os.path.join(t.out_dir, "last.pt")
    best_path = os.path.join(t.out_dir, "best.pt")
    ckpt = lambda p, step, phase, **ex: save_checkpoint(  # noqa: E731
        p, model, ema, normalizer, cfg, step, phase, names, ex)

    total_step = 0
    saved = dict(val=None, step=-1, phase=None)      # what best.pt holds now
    stop_reason = None
    rng = np.random.default_rng(cfg.data.seed + 99)

    def do_val(phase, s1, P):
        """Validate, update best.pt, return a stop reason or None."""
        accs = {}
        vtf, per_tf = validate(model, diffusion, dl_va, cfg, device, "tf", acc_out=accs)
        vro = (validate(model, diffusion, dl_va_ro, cfg, device, "ro")[0]
               if phase == 2 and dl_va_ro else None)
        metric = vro if vro is not None else vtf
        improved = metric < P["best"] - 1e-5
        if improved:
            P.update(best=metric, best_step=total_step, n_since=0)
            if t.save_best:
                ckpt(best_path, total_step, phase, val_loss=metric,
                     val_kind="rollout" if vro is not None else "teacher_forcing")
                saved.update(val=metric, step=total_step, phase=phase)
        else:
            P["n_since"] += 1
        msg = f"[p{phase}] step {s1:>7d}  VAL tf {vtf:.4f}"
        if vro is not None:
            msg += f"  ro {vro:.4f}"
        msg += (f"   best {P['best']:.4f} @ {P['best_step']}"
                + ("  *" if improved else f"  ({P['n_since']} since best)"))
        if len(per_tf) > 1:
            msg += "\n        per ESM (tf): " + ", ".join(
                f"{nm(k)} {v:.4f}" for k, v in per_tf.items())
        if accs:
            msg += "\n        ESM-id accuracy from context: " + ", ".join(
                f"{nm(k)} {v:.0%}" for k, v in accs.items())
        log(msg, flush=True)
        if t.spike_abort_ratio and metric > P["best"] * t.spike_abort_ratio:
            return (f"val {metric:.4f} > {t.spike_abort_ratio:g} x best "
                    f"{P['best']:.4f} -- collapse, aborting phase {phase}")
        if t.early_stop_patience and P["n_since"] >= t.early_stop_patience:
            return (f"no improvement for {P['n_since']} validations; best "
                    f"{P['best']:.4f} @ step {P['best_step']}")
        return None

    for phase in phases:
        if phase == 2 and 1 in phases and os.path.exists(best_path):
            shutil.copyfile(best_path, os.path.join(t.out_dir, "best_phase1.pt"))
            _load_weights(best_path, model, ema, device)
            log(f"[phase 2] reloaded best phase-1 weights (step {saved['step']}, "
                f"val {saved['val']}); copy kept as best_phase1.pt. From here on "
                f"best.pt is selected on the ROLLOUT validation loss.")
        n_steps = t.max_steps if phase == 1 else t.rollout_steps
        warm = t.warmup_steps if phase == 1 else t.rollout_warmup_steps
        base_lr = t.lr if phase == 1 else t.rollout_lr
        opt = torch.optim.AdamW(model.parameters(), lr=base_lr, betas=tuple(t.betas),
                                weight_decay=t.weight_decay)
        P = dict(best=float("inf"), best_step=-1, n_since=0)
        stop_reason = None
        it_tf = _cycle(dl_tr)
        it_ro = _cycle(dl_tr_ro) if phase == 2 else None
        run_tf, run_ro, run_ce, gnorms, n_skip, t0 = [], [], [], [], 0, time.time()
        log(f"\n=== phase {phase}: "
            + ("teacher forcing" if phase == 1 else "rollout fine-tuning")
            + f", {n_steps} steps " + "=" * 20)
        model.train()
        s1 = last_val = 0

        for step in range(n_steps):
            for gp in opt.param_groups:
                gp["lr"] = _lr(step, n_steps, warm, base_lr)
            use_ro = phase == 2 and rng.random() < t.rollout_prob
            batch = _to_device(next(it_ro if use_ro else it_tf), device)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                                enabled=use_amp):
                fn = rollout_loss if use_ro else teacher_forcing_loss
                out = fn(model, diffusion, batch, cfg, train=True)
            loss = out["loss"]
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), t.grad_clip)
            if t.skip_nonfinite_grads and not torch.isfinite(gn):
                n_skip += 1
                opt.zero_grad(set_to_none=True)
            else:
                opt.step()
                ema.update(model)
                gnorms.append(gn.item())
            (run_ro if use_ro else run_tf).append(out["diff"].item())
            if out["esm_ce"] is not None:
                run_ce.append(out["esm_ce"].item())
            total_step += 1
            s1 = step + 1

            if s1 % t.log_every == 0:
                dt = time.time() - t0
                log(f"[p{phase}] step {s1:>7d}  tf {np.mean(run_tf or [np.nan]):.4f}"
                    + (f"  ro {np.mean(run_ro or [np.nan]):.4f}" if phase == 2 else "")
                    + (f"  esm-ce {np.mean(run_ce):.3f}" if run_ce else "")
                    + f"  lr {_lr(s1, n_steps, warm, base_lr):.2e}  |g| mean "
                    f"{np.mean(gnorms or [0]):.2f} max {np.max(gnorms or [0]):.2f}  "
                    f"{t.log_every / dt:.1f} it/s" + (f"  [{n_skip} skipped]" if n_skip else ""),
                    flush=True)
                run_tf, run_ro, run_ce, gnorms, t0 = [], [], [], [], time.time()

            if dl_va is not None and s1 % t.val_every == 0:
                stop_reason = do_val(phase, s1, P)
                last_val = s1
                t0 = time.time()
            if s1 % t.ckpt_every == 0:
                ckpt(last_path, total_step, phase)
            if stop_reason:
                log(f"[stop] phase {phase}: {stop_reason}")
                break

        # always score the end of a phase, so short phases still compete
        if dl_va is not None and last_val != s1 and not stop_reason:
            do_val(phase, s1, P)
        ckpt(last_path, total_step, phase)
        if n_skip:
            log(f"[warn] skipped {n_skip} step(s) with non-finite gradients")

    have_best = t.save_best and os.path.exists(best_path)
    log(f"[done] last -> {last_path} (step {total_step})")
    if have_best and saved["val"] is not None:
        log(f"[done] best -> {best_path} (phase {saved['phase']}, step "
            f"{saved['step']}, val {saved['val']:.4f})")
    return dict(path=last_path, best_path=best_path if have_best else last_path,
                best_val=saved["val"], best_step=saved["step"],
                stop_reason=stop_reason, model=model, ema=ema,
                normalizer=normalizer, config=cfg)
