"""End-to-end smoke test of MISCH-MASCH-SSM on synthetic data.

Not a scientific test -- it proves that the whole pipeline runs (both training
phases, two ESMs, checkpointing, long autoregressive emulation started at
different points of a run, diagnostics) and that shapes line up.

    python smoke_test_ssm.py          # a few minutes on CPU
"""

import numpy as np
import torch

from misch_masch import evaluate
from misch_masch.ssm import SSMConfig, SSMSampler, train_ssm

RNG = np.random.default_rng(0)
N_TAS, N_PR = 57, 59
C = N_TAS + N_PR


def make_gmt(n_years, peak, shape):
    t = np.arange(n_years) / n_years
    if shape == "ramp":
        g = peak * t
    elif shape == "overshoot":
        g = peak * np.sin(np.pi * np.clip(t * 1.3, 0, 1)) + 0.3 * peak * t
    else:
        g = peak * (1 - np.exp(-3 * t))
    return g + 0.1 * RNG.standard_normal(n_years)


ESM_PATTERNS = [
    dict(tas=RNG.uniform(0.5, 2.5, (N_TAS, 1)), pr=RNG.uniform(-1, 1, (N_PR, 1)) * 2e-6,
         var=1.5),
    dict(tas=RNG.uniform(0.8, 3.0, (N_TAS, 1)), pr=RNG.uniform(-1, 1, (N_PR, 1)) * 2e-6,
         var=2.5),
]
AMP_TAS = RNG.uniform(2.0, 15.0, (N_TAS, 1))
AMP_PR = RNG.uniform(1e-6, 8e-6, (N_PR, 1))


def make_sim(n_years, peak, shape, esm):
    """GMT-scaled response with a lagged ("ocean") component, seasonal cycle and
    AR(1) variability; the two synthetic ESMs differ in pattern and variance."""
    p = ESM_PATTERNS[esm]
    T = n_years * 12
    g = make_gmt(n_years, peak, shape)
    lag = np.zeros_like(g)
    for k in range(1, n_years):                     # slow, path-dependent part
        lag[k] = 0.95 * lag[k - 1] + 0.05 * g[k]
    gm, lm = np.repeat(g, 12), np.repeat(lag, 12)
    seas = np.sin(2 * np.pi * (np.arange(T) % 12) / 12)[None]

    def ar1(n, sd, rho=0.6):
        e = RNG.standard_normal((n, T)) * sd
        out = np.empty_like(e)
        out[:, 0] = e[:, 0]
        for i in range(1, T):
            out[:, i] = rho * out[:, i - 1] + np.sqrt(1 - rho ** 2) * e[:, i]
        return out

    sim = np.empty((1 + C, T), dtype=np.float32)
    sim[0] = gm
    sim[1 : 1 + N_TAS] = p["tas"] * (gm + lm)[None] + AMP_TAS * seas + ar1(N_TAS, p["var"])
    sim[1 + N_TAS :] = p["pr"] * gm[None] + AMP_PR * seas + ar1(N_PR, 3e-6)
    return sim


def main():
    torch.manual_seed(0)
    sims, groups, esm_ids, strata = [], [], [], []
    for esm in (0, 1):
        for si, (peak, shape) in enumerate([(3.0, "ramp"), (2.0, "stabilise"),
                                            (4.0, "overshoot")]):
            for _ in range(3):
                sims.append(make_sim(70, peak, shape, esm))
                groups.append(f"esm{esm}/scen{si}")
                esm_ids.append(esm)
                strata.append(f"esm{esm}")

    cfg = SSMConfig()
    cfg.data.n_tas, cfg.data.n_pr = N_TAS, N_PR
    cfg.data.max_target_years = 30
    cfg.data.val_fraction = 0.34
    m = cfg.model
    m.d_model, m.depth, m.n_heads = 64, 2, 4
    m.d_hidden, m.d_year, m.d_forcing, m.attn_heads, m.d_esm = 64, 64, 32, 4, 32
    m.esm_mode, m.n_esm = "both", 2
    cfg.diffusion.sample_steps = 10
    t = cfg.train
    t.batch_size, t.max_steps, t.warmup_steps = 8, 200, 20
    t.rollout_steps, t.rollout_warmup_steps, t.rollout_years = 40, 5, 2
    t.rollout_max_warm_years, t.rollout_sample_steps = 10, 4
    t.log_every, t.val_every, t.ckpt_every, t.val_batches = 50, 100, 10**9, 2
    t.num_workers, t.device, t.amp = 0, "cpu", False
    t.out_dir = "runs/smoke_ssm"
    cfg.finalize()
    print(cfg.summary())

    out = train_ssm(sims, cfg, groups=groups, esm_ids=esm_ids, strata=strata,
                    esm_names={0: "esm0", 1: "esm1"})

    s = SSMSampler.from_checkpoint(out["best_path"], device="cpu")
    test = make_sim(120, 3.5, "overshoot", 1)
    ens = s.emulate_sim(test, n_members=4, esm_id=1, seed=1)
    n_gen = 120 - cfg.data.ctx_years
    assert ens.shape == (4, C, 12 * n_gen), ens.shape
    assert np.isfinite(ens).all()
    print(f"[smoke] tas range {ens[:, :N_TAS].min():.2f} .. {ens[:, :N_TAS].max():.2f}")

    # start mid-run (the case that broke the transformer encoder)
    late = s.emulate_sim(test, start_year=50, n_members=2, esm_id=1, seed=2,
                         progress=False)
    assert late.shape == (2, C, 12 * 70) and np.isfinite(late).all()
    print("[smoke] emulation started at year 50 OK")

    ref = np.stack([make_sim(120, 3.5, "overshoot", 1)[1:, 12 * cfg.data.ctx_years :]
                    for _ in range(4)])
    evaluate.report(ens, ref, N_TAS, gmt_monthly=test[0, 12 * cfg.data.ctx_years :])
    print("\n[smoke] ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
