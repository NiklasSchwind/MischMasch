"""Unit checks for MISCH-MASCH-SSM (the parts that are easy to get silently wrong).

    python tests_ssm.py          # ~1 min on CPU
"""

import os
import tempfile

import numpy as np
import torch

from misch_masch.data import Normalizer
from misch_masch.diffusion import Diffusion
from misch_masch.ssm import (SegmentDataset, SSMConfig, SSMSampler, build_ssm,
                             collate_segments, forcing_features,
                             stratified_group_split, train_ssm)
from misch_masch.ssm.data import from_year_blocks, to_year_blocks
from misch_masch.ssm.model import infill_loss, years_to_window, window_to_years
from misch_masch.ssm.train import rollout_loss, teacher_forcing_loss

N_TAS, N_PR = 6, 7
C = N_TAS + N_PR
RNG = np.random.default_rng(0)
OUT = tempfile.mkdtemp(prefix="ssm_tests_")


def tiny_cfg(**over):
    cfg = SSMConfig()
    cfg.data.n_tas, cfg.data.n_pr = N_TAS, N_PR
    cfg.data.ctx_years, cfg.data.max_target_years, cfg.data.n_dit_targets = 5, 15, 2
    cfg.data.segments_per_sim = 8
    cfg.data.esm_ctx_years = 5
    m = cfg.model
    m.d_model, m.depth, m.n_heads = 32, 2, 4
    m.d_hidden, m.d_year, m.d_forcing, m.attn_heads, m.d_esm = 32, 32, 16, 4, 16
    t = cfg.train
    t.device, t.amp, t.num_workers = "cpu", False, 0
    t.batch_size, t.max_steps, t.warmup_steps = 4, 6, 2
    t.rollout_steps, t.rollout_warmup_steps = 4, 1
    t.rollout_years, t.rollout_max_warm_years, t.rollout_sample_steps = 2, 4, 2
    t.log_every, t.val_every, t.ckpt_every, t.val_batches = 10**9, 3, 10**9, 2
    cfg.diffusion.n_train_steps, cfg.diffusion.sample_steps = 100, 4
    for k, v in over.items():
        obj, attr = k.split(".")
        setattr(getattr(cfg, obj), attr, v)
    return cfg.finalize()


def make_sim(n_years=40, offset=0.0):
    T = n_years * 12
    g = np.repeat(np.linspace(0, 3, n_years) + 0.1 * RNG.standard_normal(n_years), 12)
    sim = np.empty((1 + C, T))
    sim[0] = g
    seas = 10 * np.sin(2 * np.pi * np.arange(T) / 12)
    sim[1 : 1 + N_TAS] = RNG.standard_normal((N_TAS, T)) + g + seas + offset
    sim[1 + N_TAS :] = np.abs(RNG.standard_normal((N_PR, T))) * 3e-6
    return sim


# --------------------------------------------------------------------------


def test_config_roundtrip():
    cfg = tiny_cfg(**{"model.rnn_type": "lstm", "model.esm_mode": "both",
                      "model.n_esm": 3})
    p = os.path.join(OUT, "c.json")
    cfg.save(p)
    c2 = SSMConfig.load(p)
    assert c2.to_dict() == cfg.to_dict()
    for bad in ({"model.esm_mode": "foo"}, {"model.rnn_type": "rnn"},
                {"data.forcing_features": ("gmt", "year")},
                {"train.rollout_dit_context": "x"}):
        try:
            tiny_cfg(**bad)
        except ValueError:
            continue
        raise AssertionError(f"accepted invalid {bad}")
    print("  config roundtrip + validation OK")


def test_year_blocks_roundtrip():
    y = RNG.standard_normal((C, 12 * 7)).astype(np.float32)
    assert np.array_equal(from_year_blocks(to_year_blocks(y)), y)
    yt = torch.from_numpy(to_year_blocks(y)).unsqueeze(0)
    w = years_to_window(yt)
    assert torch.equal(w[0], torch.from_numpy(y))
    assert torch.equal(window_to_years(w), yt)
    # year k of the blocks really is columns 12k..12k+11
    assert np.array_equal(to_year_blocks(y)[3], y[:, 36:48])
    print("  year-block <-> window layout OK")


def test_forcing_features_start_invariant():
    g = RNG.standard_normal(30).astype(np.float32)
    f_full = forcing_features(g, ("gmt", "dgmt"))
    f_seg = forcing_features(g[10:], ("gmt", "dgmt"))
    assert f_seg[0, 1] == 0.0
    assert np.allclose(f_seg[1:], f_full[11:])
    print("  forcing features depend only on the segment")


def test_segments():
    cfg = tiny_cfg()
    sims = [make_sim(40), make_sim(25)]
    nrm = Normalizer.fit(sims, cfg.data)
    ds = SegmentDataset(sims, nrm, cfg, train=True)
    starts, lens = [], []
    for i in range(400):
        it = ds[i]
        n = ds.n_years(ds.sim_of(i))
        s, L = int(it["start"]), it["y"].shape[0]
        assert cfg.data.ctx_years + 1 <= L <= cfg.data.ctx_years + cfg.data.max_target_years
        assert s + L <= n
        # the segment holds the right data
        assert torch.equal(it["y"], torch.from_numpy(ds.Y[ds.sim_of(i)][s : s + L]))
        starts.append(s)
        lens.append(L)
    frac0 = np.mean(np.asarray(starts) == 0)
    assert 0.35 < frac0 < 0.7, frac0              # p_sim_start=0.5 + uniform hits
    assert max(starts) > 15, "starts never go deep into the run"
    cfg1 = tiny_cfg(**{"data.p_sim_start": 1.0})
    ds1 = SegmentDataset(sims, nrm, cfg1)
    assert all(int(ds1[i]["start"]) == 0 for i in range(50))
    dsf = SegmentDataset(sims, nrm, cfg, fixed_years=30)
    assert dsf.n_sims == 1 and all(dsf[i]["y"].shape[0] == 30 for i in range(20))
    dv = SegmentDataset(sims, nrm, cfg, train=False)
    assert torch.equal(dv[3]["y"], dv[3]["y"])
    b = collate_segments([ds[i] for i in range(6)])
    assert b["valid"].sum(1).tolist() == b["n_valid"].tolist()
    print(f"  segments OK (start==0 in {frac0:.0%}, max start {max(starts)}, "
          f"lengths {min(lens)}-{max(lens)})")


def test_rnn_causality():
    """h_k may depend on years < k only (and on forcing <= k)."""
    cfg = tiny_cfg(**{"model.esm_mode": "none"})
    model = build_ssm(cfg).eval()
    B, L = 2, 12
    y = torch.randn(B, L, C, 12)
    f = torch.randn(B, L, cfg.data.n_forcing)
    with torch.no_grad():
        H1, _ = model.rnn.run(y, model.embed_forcing(f), None)
        y2, f2 = y.clone(), f.clone()
        y2[:, 6] += 5.0                       # year 6 is read when making h_7
        f2[:, 9] += 5.0                       # forcing of year 9 enters h_9
        H2, _ = model.rnn.run(y2, model.embed_forcing(f2), None)
    same = (H1 - H2).abs().amax(dim=(0, 2))
    assert same[:7].max() == 0, same
    assert same[7] > 0 and same[9] > 0
    print("  RNN is causal (year k-1 -> h_k, forcing k -> h_k)")


def test_continuation_equals_full_unroll():
    """run() on a prefix + step() must equal run() on the whole sequence --
    this is what inference and rollout training rely on."""
    cfg = tiny_cfg(**{"model.esm_mode": "context", "model.rnn_type": "lstm"})
    model = build_ssm(cfg).eval()
    y = torch.randn(2, 10, C, 12)
    f = torch.randn(2, 10, cfg.data.n_forcing)
    with torch.no_grad():
        e = model.esm_embedding(y[:, :5], f[:, :5])
        Fe = model.embed_forcing(f)
        H, _ = model.rnn.run(y, Fe, e)
        Hp, st = model.rnn.run(y[:, :6], Fe[:, :6], e)
        hs = list(Hp.unbind(1))
        for k in range(6, 10):
            st, h = model.rnn.step(st, y[:, k - 1], Fe[:, k], e)
            hs.append(h)
    assert torch.allclose(torch.stack(hs, 1), H, atol=1e-6)
    print("  prefix-run + stepping == full unroll")


def test_loss_ignores_context_prediction():
    """The infilling loss must only score the generated (last) year."""
    cfg = tiny_cfg(**{"model.esm_mode": "none"})
    model = build_ssm(cfg)
    dif = Diffusion(100)
    W = cfg.data.window
    torch.manual_seed(0)
    # make the output head non-zero so the DiT predicts something
    torch.nn.init.normal_(model.dit.out_proj.weight, std=0.1)
    x0 = torch.randn(3, C, W)
    H = torch.randn(3, cfg.data.window_years, cfg.model.d_hidden)
    g = torch.Generator().manual_seed(0)
    l1 = infill_loss(model, dif, x0, H, None, g)
    x0b = x0.clone()
    x0b[:, :, -12:] += 3.0                    # change the target year
    g = torch.Generator().manual_seed(0)
    l2 = infill_loss(model, dif, x0b, H, None, g)
    assert not torch.isclose(l1, l2)
    print("  loss is computed on the target year")


def test_esm_context_is_decoupled():
    """With p_esm_ctx_other=1 the ESM chunk comes from ANOTHER simulation of
    the SAME ESM; with 0 it is the last esm_ctx_years of the own context."""
    sims = [make_sim(30, offset=10.0 * (i % 2)) for i in range(6)]
    esm = [i % 2 for i in range(6)]
    cfg = tiny_cfg(**{"data.p_esm_ctx_other": 1.0, "data.esm_ctx_years": 4})
    nrm = Normalizer.fit(sims, cfg.data)
    ds = SegmentDataset(sims, nrm, cfg, esm_ids=esm)

    def where(item):
        hits = [(k, st) for k in range(ds.n_sims) for st in range(ds.n_years(k) - 3)
                if torch.equal(torch.from_numpy(ds.Y[k][st : st + 4]), item["y_esm"])]
        assert len(hits) == 1
        return hits[0]
    for i in range(40):
        k, _ = where(ds[i])
        assert k != ds.sim_of(i) and ds.esm[k] == ds.esm[ds.sim_of(i)]
    cfg0 = tiny_cfg(**{"data.p_esm_ctx_other": 0.0, "data.esm_ctx_years": 4})
    ds0 = SegmentDataset(sims, nrm, cfg0, esm_ids=esm)
    for i in range(40):
        it = ds0[i]
        assert torch.equal(it["y_esm"], it["y"][cfg0.data.ctx_years - 4 : cfg0.data.ctx_years])
    b = collate_segments([ds[i] for i in range(5)])
    assert b["y_esm"].shape == (5, 4, C, 12) and b["f_esm"].shape[:2] == (5, 4)
    print("  ESM-encoder context drawn from other runs of the same ESM")


def test_esm_identity_loss():
    cfg = tiny_cfg(**{"model.esm_mode": "context", "model.n_esm": 3,
                      "train.esm_id_loss_weight": 0.5})
    sims = [make_sim(30, offset=5.0 * (i % 3)) for i in range(6)]
    nrm = Normalizer.fit(sims, cfg.data)
    model, dif = _wake(build_ssm(cfg)), Diffusion(100)
    ds = SegmentDataset(sims, nrm, cfg, esm_ids=[i % 3 for i in range(6)])
    out = teacher_forcing_loss(model, dif, collate_segments([ds[i] for i in range(6)]), cfg)
    assert out["esm_ce"] is not None and 0 <= out["esm_acc"] <= 1
    st = cfg.train.state_loss_weight * out["state"] if out["state"] is not None else 0.0
    assert torch.isclose(out["loss"], out["metric"] + 0.5 * out["esm_ce"] + st)
    out["loss"].backward()
    assert model.esm_classifier.weight.grad.abs().sum() > 0
    assert model.ctx_encoder.phi[0].weight.grad.abs().sum() > 0
    # the head can learn to separate three ESMs with clearly different climates
    opt = torch.optim.Adam(list(model.ctx_encoder.parameters())
                           + list(model.esm_classifier.parameters()), lr=3e-3)
    for _ in range(60):
        b = collate_segments([ds[i] for i in range(12)])
        e = model.context_embedding(b["y_esm"], b["f_esm"])
        ce = torch.nn.functional.cross_entropy(model.esm_classifier(e), b["esm_id"])
        opt.zero_grad()
        ce.backward()
        opt.step()
    assert ce.item() < 0.3, ce.item()
    # weight 0 switches the term off
    cfg0 = tiny_cfg(**{"model.esm_mode": "context", "model.n_esm": 3,
                       "train.esm_id_loss_weight": 0.0})
    out0 = teacher_forcing_loss(build_ssm(cfg0), dif,
                                collate_segments([ds[i] for i in range(3)]), cfg0)
    assert out0["esm_ce"] is None
    print(f"  ESM-identity loss wired in and learnable (ce {ce.item():.3f})")


def test_split():
    groups = [f"m{m}/s{s}" for m in range(3) for s in range(5) for _ in range(2)]
    strata = [g.split("/")[0] for g in groups]
    tr, va = stratified_group_split(len(groups), groups, 0.2, 0, strata)
    gt, gv = {groups[i] for i in tr}, {groups[i] for i in va}
    assert not gt & gv
    assert {strata[i] for i in va} == {"m0", "m1", "m2"}
    print("  stratified group split: no leakage, every ESM validated")


def _wake(model):
    """adaLN-Zero makes the DiT output (and hence every conditioning gradient)
    exactly zero at init; perturb so gradient-flow checks mean something."""
    torch.nn.init.normal_(model.dit.out_proj.weight, std=0.1)
    torch.nn.init.normal_(model.dit.ada_out[1].weight, std=0.02)
    for blk in model.dit.blocks:
        torch.nn.init.normal_(blk.ada[1].weight, std=0.02)
    return model


def _train(cfg, sims, esm_ids=None):
    return train_ssm(sims, cfg, groups=[f"g{i % 3}" for i in range(len(sims))],
                     esm_ids=esm_ids, strata=None, esm_names={0: "A", 1: "B"},
                     verbose=False)


def test_train_both_phases_and_sample():
    cfg = tiny_cfg(**{"train.out_dir": os.path.join(OUT, "run1"),
                      "data.val_fraction": 0.34, "model.esm_mode": "both",
                      "model.n_esm": 2})
    sims = [make_sim(40, offset=0.0 if i % 2 else 2.0) for i in range(6)]
    esm = [i % 2 for i in range(6)]
    out = _train(cfg, sims, esm)
    d = cfg.train.out_dir
    for f in ("best.pt", "last.pt", "best_phase1.pt", "config.json"):
        assert os.path.exists(os.path.join(d, f)), f
    ck = torch.load(os.path.join(d, "best.pt"), weights_only=False)
    assert ck["phase"] == 2 and ck["esm_names"] == {0: "A", 1: "B"}

    s = SSMSampler.from_checkpoint(out["best_path"], device="cpu")
    assert s.esm_id_of("B") == 1
    sim = sims[0]
    a = s.emulate_sim(sim, n_members=3, esm_id=1, seed=3, progress=False)
    b = s.emulate_sim(sim, n_members=3, esm_id=1, seed=3, progress=False)
    c = s.emulate_sim(sim, n_members=3, esm_id=1, seed=4, progress=False)
    n_gen = 40 - cfg.data.ctx_years
    assert a.shape == (3, C, 12 * n_gen) and np.isfinite(a).all()
    assert np.allclose(a, b) and not np.allclose(a, c)
    assert a.std(0).mean() > 0, "no member spread"

    # start the emulation anywhere in the run
    late = s.emulate_sim(sim, start_year=25, n_members=2, esm_id=1, seed=0,
                         progress=False)
    assert late.shape == (2, C, 12 * 15)

    # include_context returns the real context years unchanged
    full = s.sample(sim[:, : 12 * 8], sim[0, 12 * 8 :: 12][:4], n_members=2,
                    esm_id=0, include_context=True, progress=False, seed=0)
    ctx = cfg.data.ctx_years
    assert full.shape == (2, C, 12 * (ctx + 4))
    assert np.allclose(full[0, :, : 12 * ctx], sim[1:, 12 * (8 - ctx) : 12 * 8],
                       rtol=1e-4, atol=1e-8)

    # separate ESM context (e.g. piControl): several chunks pooled
    pc = make_sim(30, offset=0.0)
    e1 = s.embed(pc)
    assert e1.shape == (30 // cfg.data.esm_ctx_years, cfg.model.d_esm)
    assert s.embed(pc, average=True).shape == (cfg.model.d_esm,)
    probs = s.predict_esm(pc)
    assert set(probs) == {"A", "B"} and abs(sum(probs.values()) - 1) < 1e-5
    q = s.emulate_sim(sim, n_members=2, esm_id=1, seed=3, esm_context=pc,
                      progress=False)
    assert q.shape == a[:2].shape and not np.allclose(q, a[:2])

    # GMT projection hook binds
    w = np.ones(N_TAS) / N_TAS
    gfut = np.linspace(1, 2, 3)
    p = s.sample(sim[:, : 12 * ctx], gfut, n_members=2, esm_id=0, progress=False,
                 area_weights=w, seed=1)
    resid = np.abs(p[:, :N_TAS].mean(1) - np.repeat(gfut, 12)[None]).max()
    assert resid < 1e-2, resid
    print(f"  phase 1 + phase 2 training, checkpoints, sampling OK "
          f"(spread {a.std(0).mean():.3g}, projection resid {resid:.1e})")


def test_every_esm_mode_and_rnn_type():
    sims = [make_sim(30) for _ in range(3)]
    for mode in ("context", "onehot", "both", "none"):
        for rt in ("gru", "lstm"):
            cfg = tiny_cfg(**{"model.esm_mode": mode, "model.rnn_type": rt,
                              "model.n_esm": 2, "model.dit_latent_mode":
                              "all" if rt == "gru" else "target"})
            nrm = Normalizer.fit(sims, cfg.data)
            model, dif = _wake(build_ssm(cfg)), Diffusion(100)
            ds = SegmentDataset(sims, nrm, cfg, esm_ids=[0, 1, 0])
            l = teacher_forcing_loss(model, dif, collate_segments([ds[i] for i in range(4)]), cfg)["loss"]
            dsr = SegmentDataset(sims, nrm, cfg, esm_ids=[0, 1, 0],
                                 fixed_years=cfg.rollout_segment_years)
            lr = rollout_loss(model, dif, collate_segments([dsr[i] for i in range(3)]), cfg)["loss"]
            (l + lr).backward()
            assert torch.isfinite(l) and torch.isfinite(lr)
            assert model.rnn.year_enc[0].weight.grad.abs().sum() > 0
            if model.ctx_encoder is not None:
                assert model.ctx_encoder.phi[0].weight.grad.abs().sum() > 0
    print("  all esm modes x {gru, lstm} x {all, target} latents: losses + grads OK")


def test_rollout_gradient_reaches_rnn_through_generated_years():
    cfg = tiny_cfg(**{"model.esm_mode": "none", "train.rollout_max_warm_years": 0,
                      "data.rnn_input_noise": 0.0})
    sims = [make_sim(30) for _ in range(2)]
    nrm = Normalizer.fit(sims, cfg.data)
    model, dif = _wake(build_ssm(cfg)), Diffusion(100)
    dsr = SegmentDataset(sims, nrm, cfg, fixed_years=cfg.rollout_segment_years)
    batch = collate_segments([dsr[i] for i in range(2)])
    loss = rollout_loss(model, dif, batch, cfg)["loss"]
    loss.backward()
    assert model.rnn.cell.weight_hh.grad.abs().sum() > 0
    print("  rollout loss back-propagates into the recurrent cell")


def test_early_stop_moves_on_to_phase_2():
    """Phase-1 early stop must hand over to phase 2 (not end training), and
    phase 2 must reselect best.pt on its own metric."""
    import misch_masch.ssm.train as T
    cfg = tiny_cfg(**{"train.out_dir": os.path.join(OUT, "run_es"),
                      "data.val_fraction": 0.5, "train.max_steps": 100,
                      "train.rollout_steps": 12, "train.val_every": 2,
                      "train.early_stop_patience": 2, "train.spike_abort_ratio": 0,
                      "model.esm_mode": "none"})
    sims = [make_sim(30) for _ in range(4)]
    # phase 1: 1.0, 0.8, 0.9, 0.95 -> stops at step 8; phase 2 (tf, ro) pairs
    seq = iter([1.0, 0.8, 0.9, 0.95] + [9.9, 0.7, 9.9, 0.6] + [9.9, 0.65] * 20)
    orig = T.validate
    T.validate = lambda *a, **k: (next(seq), {0: 0.0})
    try:
        out = train_ssm(sims, cfg, groups=["a", "a", "b", "b"], verbose=False)
    finally:
        T.validate = orig
    ck1 = torch.load(os.path.join(cfg.train.out_dir, "best_phase1.pt"), weights_only=False)
    assert ck1["phase"] == 1 and ck1["step"] == 4 and abs(ck1["extra"]["val_loss"] - 0.8) < 1e-9
    assert out["best_val"] == 0.6 and out["best_step"] == 8 + 4, out
    ck = torch.load(out["best_path"], weights_only=False)
    assert ck["phase"] == 2 and ck["extra"]["val_kind"] == "rollout"
    print("  phase-1 early stop -> phase 2, best.pt reselected on rollout loss")


def test_path_features():
    from misch_masch.ssm.data import forcing_features as ff
    g = np.r_[np.zeros(50), np.linspace(0, 3, 100), np.linspace(3, 1, 100)].astype(np.float32)
    names = ("gmt", "dgmt", "ema30", "ema300", "gap30", "trend50", "peak", "below_peak")
    f = ff(g, names)
    col = {n: f[:, i] for i, n in enumerate(names)}
    assert np.allclose(col["ema30"][:50], 0) and col["ema30"][149] < g[149]   # lags warming
    assert col["ema300"][-1] < col["ema30"][-1] or col["ema30"][-1] < g[149]
    assert np.isclose(col["peak"][-1], 3.0, atol=1e-5) and col["below_peak"][-1] < -1.9
    assert np.isclose(col["trend50"][120], g[120] - g[71])
    # same GMT at the end of warming vs the end of cooling, different slow states
    k_up = int(np.argmin(np.abs(g[50:150] - 1.0))) + 50
    assert abs(col["gap30"][k_up] - col["gap30"][-1]) > 0.3
    # dataset slices the WHOLE-record features
    cfg = tiny_cfg()
    assert cfg.data.features_from_record_start
    sims = [make_sim(40) for _ in range(2)]
    nrm = Normalizer.fit(sims, cfg.data)
    ds = SegmentDataset(sims, nrm, cfg)
    it = ds[3]
    s0, L = int(it["start"]), it["y"].shape[0]
    full = ff(nrm.transform_gmt(sims[ds.source[ds.sim_of(3)]][0, ::12]), cfg.data.forcing_features)
    assert np.allclose(it["f"].numpy(), full[s0 : s0 + L])
    print(f"  path features (EMAs, gaps, trend, peak) over the whole record "
          f"({cfg.data.n_forcing} features)")


def test_v1_config_and_checkpoint_load_as_v1():
    import json
    d = tiny_cfg().to_dict()
    for k in ("forcing_features", "features_from_record_start", "p_short_prefix",
              "prefix_noise", "min_prefix_years", "esm_ctx_years", "p_esm_ctx_other"):
        d["data"].pop(k)
    for k in ("esm_latent", "esm_prior", "forced_head", "residual_diffusion"):
        d["model"].pop(k)
    for k in ("bptt_years", "forced_loss_weight", "esm_kl_weight", "esm_np_kl_weight",
              "esm_id_loss_weight"):
        d["train"].pop(k)
    c = SSMConfig.from_dict(json.loads(json.dumps(d)))
    assert c.data.forcing_features == ("gmt", "dgmt") and not c.data.features_from_record_start
    assert not c.model.forced_head and not c.model.residual_diffusion
    assert c.model.esm_latent == "point" and c.train.bptt_years == 0
    assert c.data.p_short_prefix == 0 and c.data.prefix_noise == 0
    # a v1-shaped model builds, saves and loads through the sampler
    from misch_masch.ssm.train import EMA, save_checkpoint
    sims = [make_sim(30) for _ in range(2)]
    nrm = Normalizer.fit(sims, c.data)
    m = build_ssm(c)
    assert m.forced is None and not m.residual
    path = os.path.join(OUT, "v1.pt")
    save_checkpoint(path, m, EMA(m), nrm, c, 0, 1)
    smp = SSMSampler.from_checkpoint(path, device="cpu")
    out = smp.emulate_sim(sims[0], n_members=2, steps=2, seed=0, progress=False)
    assert out.shape == (2, C, 12 * (30 - c.data.ctx_years))
    print("  v1 configs/checkpoints load with v1 behaviour")


def test_residual_and_forced_head():
    cfg = tiny_cfg(**{"model.esm_mode": "none"})
    assert cfg.model.forced_head and cfg.model.residual_diffusion
    sims = [make_sim(30) for _ in range(3)]
    nrm = Normalizer.fit(sims, cfg.data)
    model, dif = _wake(build_ssm(cfg)), Diffusion(100)
    torch.nn.init.normal_(model.forced.net[-1].weight, std=0.05)
    ds = SegmentDataset(sims, nrm, cfg)
    b = collate_segments([ds[i] for i in range(4)])
    out = teacher_forcing_loss(model, dif, b, cfg)
    assert out["forced"] is not None
    assert torch.isclose(out["metric"], out["diff"] + cfg.train.forced_loss_weight * out["forced"])
    # the diffusion loss must NOT train the forced head (residual uses a detached mean)
    model.zero_grad()
    out["diff"].backward()
    g = model.forced.net[-1].weight.grad
    assert g is None or g.abs().sum() == 0
    # ... the forced loss must
    model.zero_grad()
    teacher_forcing_loss(model, dif, b, cfg)["forced"].backward()
    assert model.forced.net[-1].weight.grad.abs().sum() > 0
    assert model.rnn.cell.weight_hh.grad.abs().sum() > 0       # shapes the latent too
    print("  forced-mean head: own loss trains head + RNN, diffusion sees residuals")


def test_short_prefix_drops_years():
    from misch_masch.ssm.model import infill_loss
    cfg = tiny_cfg(**{"model.esm_mode": "none", "data.p_short_prefix": 1.0,
                      "data.min_prefix_years": 4, "data.prefix_noise": 0.0})
    model, dif = _wake(build_ssm(cfg)).eval(), Diffusion(100)     # eval: no dropout
    W = cfg.data.window
    x0 = torch.randn(3, C, W)
    H = torch.randn(3, cfg.data.window_years, cfg.model.d_hidden)
    l1 = infill_loss(model, dif, x0, H, None, torch.Generator().manual_seed(0), augment=True)
    x0b = x0.clone()
    x0b[:, :, :12] += 5.0                     # first year: dropped (prefix = last 4 of 5)
    l2 = infill_loss(model, dif, x0b, H, None, torch.Generator().manual_seed(0), augment=True)
    assert torch.isclose(l1, l2), (l1, l2)
    x0c = x0.clone()
    x0c[:, :, 12:24] += 5.0                   # second year: part of the prefix
    l3 = infill_loss(model, dif, x0c, H, None, torch.Generator().manual_seed(0), augment=True)
    assert not torch.isclose(l1, l3)
    print("  shortened DiT prefix: dropped years carry no information")


def test_tbptt_same_forward():
    cfg = tiny_cfg(**{"model.esm_mode": "none"})
    model = build_ssm(cfg)
    y = torch.randn(2, 30, C, 12)
    Fe = model.embed_forcing(torch.randn(2, 30, cfg.data.n_forcing))
    H1, _ = model.rnn.run(y, Fe, None)
    H2, _ = model.rnn.run(y, Fe, None, detach_every=7)
    assert torch.allclose(H1, H2, atol=1e-6)
    # with truncation, the last year's latent has no gradient path to year 0's input
    y0 = y.clone().requires_grad_(True)
    H3, _ = model.rnn.run(y0, Fe.detach(), None, detach_every=7)
    (H3[:, -1] * torch.randn_like(H3[:, -1])).sum().backward()  # (LayerNorm: plain sum ~ const)
    assert y0.grad[:, 0].abs().sum() == 0 and y0.grad[:, -2].abs().sum() > 0
    print("  truncated BPTT: identical forward, gradients cut")


def test_gaussian_esm_latent():
    sims = [make_sim(30, offset=4.0 * (i % 3)) for i in range(6)]
    esm = [i % 3 for i in range(6)]
    for prior, np_w in (("standard", 0.0), ("hierarchical", 0.1)):
        cfg = tiny_cfg(**{"model.esm_mode": "context", "model.esm_latent": "gaussian",
                          "model.esm_prior": prior, "model.d_esm": 8, "model.n_esm": 3,
                          "train.esm_np_kl_weight": np_w, "train.esm_kl_weight": 0.01})
        nrm = Normalizer.fit(sims, cfg.data)
        model, dif = _wake(build_ssm(cfg)), Diffusion(100)
        ds = SegmentDataset(sims, nrm, cfg, esm_ids=esm)
        out = teacher_forcing_loss(model, dif, collate_segments([ds[i] for i in range(6)]), cfg)
        assert out["esm_kl"] is not None and torch.isfinite(out["esm_kl"])
        assert (out["esm_np_kl"] is not None) == (np_w > 0)
        out["loss"].backward()
        assert model.ctx_encoder.phi[0].weight.grad.abs().sum() > 0
        if prior == "hierarchical":
            assert model.esm_centres.weight.grad.abs().sum() > 0
        z = model.sample_prior(5)
        assert z.shape == (5, 8)
    print("  gaussian ESM latent: KL, hierarchical prior, NP term, prior sampling")


def test_gaussian_training_and_esm_sampling():
    cfg = tiny_cfg(**{"train.out_dir": os.path.join(OUT, "run_gauss"),
                      "data.val_fraction": 0.34, "model.esm_mode": "context",
                      "model.esm_latent": "gaussian", "model.esm_prior": "hierarchical",
                      "model.d_esm": 8, "model.n_esm": 2, "train.esm_np_kl_weight": 0.01})
    sims = [make_sim(40, offset=0.0 if i % 2 else 2.0) for i in range(6)]
    out = _train(cfg, sims, [i % 2 for i in range(6)])
    s = SSMSampler.from_checkpoint(out["best_path"], device="cpu")
    sim = sims[0]
    kw = dict(n_members=3, steps=2, seed=1, progress=False)
    a = s.emulate_sim(sim, esm_sample="mean", **kw)
    p = s.emulate_sim(sim, esm_sample="posterior", **kw)
    n = s.emulate_sim(sim, esm_sample="prior", **kw)
    zz = s.emulate_sim(sim, esm_z=np.zeros(8), **kw)
    for name, x in (("posterior", p), ("prior", n), ("explicit z", zz)):
        assert x.shape == a.shape and np.isfinite(x).all()
        assert np.abs(x - a).max() > 0, f"{name} sampling had no effect"
    ens, forced = s.emulate_sim(sim, return_forced=True, **kw)
    assert forced.shape == ens.shape and np.isfinite(forced).all()
    tf = s.emulate_sim(sim, rnn_teacher_forcing=True, **kw)
    assert tf.shape == a.shape and np.abs(tf - a).max() > 0
    print("  gaussian latent trains; mean / posterior / prior / explicit z sampling, "
          "forced fields and RNN-teacher-forced diagnostic OK")


def test_scenario_sampling_weights():
    from misch_masch.ssm.train import _sim_weights
    cfg = tiny_cfg()
    sims = [make_sim(30) for _ in range(4)]
    nrm = Normalizer.fit(sims, cfg.data)
    ds = SegmentDataset(sims, nrm, cfg, sim_indices=[0, 1, 2, 3])
    w0 = _sim_weights(ds, cfg, False)
    w1 = _sim_weights(ds, cfg, False, extra=[1, 1, 3, 1])
    assert np.isclose(w1[2] / w1[0], 3 * w0[2] / w0[0])
    print("  scenario up-weighting OK")


def test_unknown_history_features():
    from misch_masch.ssm.data import (_state_table, forcing_features as ff,
                                      forcing_features_torch as fft)
    names = SSMConfig().data.forcing_features
    assert "avail" in names
    g = np.cumsum(RNG.standard_normal(120)) * 0.1
    T = _state_table(g, names)
    seg = g[40:100]
    # naive torch == numpy on the segment alone (ramp)
    a = ff(seg, names, ramp_years=300)
    b = fft(torch.tensor(seg)[None], names, None, 300)[0].numpy()
    assert np.allclose(a, b, atol=1e-5)
    # with the TRUE initial state the slow features equal the full-record ones
    full = ff(g, names)[40:100]
    c = fft(torch.tensor(seg)[None], names, torch.tensor(T[40])[None], 300)[0].numpy()
    slow = [i for i, n in enumerate(names) if n.startswith(("ema", "gap")) or "peak" in n]
    assert np.allclose(full[:, slow], c[:, slow], atol=1e-5)
    ia = names.index("avail")
    assert np.all(full[:, ia] == 1) and np.isclose(c[0, ia], 1 / 300)
    print("  unknown-history features: naive and true-init recursions match numpy")


def test_truncation_branch_and_warm_starts():
    from misch_masch.ssm.train import _segment_forcing
    sims = [make_sim(40) for _ in range(4)]
    cfg = tiny_cfg(**{"data.p_truncate_history": 1.0, "model.esm_mode": "none"})
    nrm = Normalizer.fit(sims, cfg.data)
    model = build_ssm(cfg)
    ia = cfg.data.forcing_features.index("avail")
    ds = SegmentDataset(sims, nrm, cfg)
    b = collate_segments([ds[i] for i in range(6)])
    f, st, _ = _segment_forcing(model, b, cfg, None, train=True)
    assert st is not None and torch.isfinite(st)
    assert torch.all(f[:, 0, ia] < 0.01)                      # all truncated: ramp
    cfg0 = tiny_cfg(**{"data.p_truncate_history": 0.0, "model.esm_mode": "none"})
    f0, _, _ = _segment_forcing(build_ssm(cfg0), b, cfg0, None, train=True)
    assert torch.equal(f0, b["f"])                            # known history: untouched
    # warm-start runs: always truncated, never supervise the estimator
    dsw = SegmentDataset(sims, nrm, cfg0, known_history=[False] * 4)
    bw = collate_segments([dsw[i] for i in range(4)])
    assert torch.all(bw["f"][:, 0, ia] < 0.01)
    fw, stw, _ = _segment_forcing(build_ssm(cfg0), bw, cfg0, None, train=True)
    assert stw is None and torch.all(fw[:, 0, ia] < 0.01)
    # the ESM encoder's chunks always use chunk-local features
    assert torch.all(b["f_esm"][:, 0, ia] < 0.01)
    print("  truncation branch, warm-start runs and chunk-local ESM features OK")


def test_state_estimator_learns_disequilibrium():
    """Fields that carry a lagged (ocean-like) response let the estimator
    recover the slow state far better than the naive 'equilibrium' guess."""
    cfg = tiny_cfg(**{"model.esm_mode": "none", "data.ctx_years": 6,
                      "data.esm_ctx_years": 6, "data.min_prefix_years": 1})
    sims = []
    for k in range(8):
        n = 120
        g = np.r_[np.zeros(20), np.linspace(0, 3 + k * 0.3, 60), np.linspace(3 + k * 0.3, 1, 40)]
        g = g + 0.05 * RNG.standard_normal(n)
        lag = np.zeros(n)
        for t in range(1, n):
            lag[t] = lag[t - 1] + (g[t] - lag[t - 1]) / 30
        sim = np.empty((1 + C, 12 * n))
        sim[0] = np.repeat(g, 12)
        sim[1 : 1 + N_TAS] = np.repeat(lag, 12)[None] * np.linspace(0.5, 2, N_TAS)[:, None] \
            + 0.1 * RNG.standard_normal((N_TAS, 12 * n))
        sim[1 + N_TAS :] = np.abs(RNG.standard_normal((N_PR, 12 * n))) * 3e-6
        sims.append(sim)
    nrm = Normalizer.fit(sims, cfg.data)
    ds = SegmentDataset(sims, nrm, cfg, train=True)
    model = build_ssm(cfg)
    opt = torch.optim.Adam(model.state_est.parameters(), lr=2e-3)
    ctx = cfg.data.ctx_years
    for step in range(300):
        b = collate_segments([ds[i] for i in RNG.integers(0, len(ds), 32)])
        est = model.estimate_state(b["y"][:, :ctx], b["g"][:, :ctx])
        loss = ((est - b["state0"]) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    b = collate_segments([ds[i] for i in RNG.integers(0, len(ds), 256)])
    with torch.no_grad():
        est = model.estimate_state(b["y"][:, :ctx], b["g"][:, :ctx])
    naive = b["g"][:, :1].expand_as(b["state0"])
    e_est = ((est - b["state0"]) ** 2).mean().item()
    e_nai = ((naive - b["state0"]) ** 2).mean().item()
    assert e_est < 0.5 * e_nai, (e_est, e_nai)
    print(f"  state estimator learns the slow state (mse {e_est:.3f} vs naive {e_nai:.3f})")


def test_start_anywhere_inference():
    cfg = tiny_cfg(**{"train.out_dir": os.path.join(OUT, "run_hist"), "model.esm_mode": "none",
                      "data.val_fraction": 0.0})
    sims = [make_sim(40) for _ in range(3)]
    out = train_ssm(sims, cfg, verbose=False)
    s = SSMSampler.from_checkpoint(out["path"], device="cpu")
    sim = sims[0]
    kw = dict(start_year=20, n_members=2, steps=2, seed=0, progress=False)
    h = s.emulate_sim(sim, slow_state="history", **kw)
    e = s.emulate_sim(sim, slow_state="estimate", **kw)
    n = s.emulate_sim(sim, slow_state="naive", **kw)
    assert h.shape == e.shape == n.shape and np.isfinite(e).all()
    assert np.abs(h - e).max() > 0 and np.abs(e - n).max() > 0
    # "estimate" only uses the context: changing earlier years changes nothing
    sim2 = sim.copy()
    sim2[:, : 12 * 10] += 3.0
    assert np.allclose(s.emulate_sim(sim2, slow_state="estimate", **kw), e)
    assert np.abs(s.emulate_sim(sim2, slow_state="history", **kw) - h).max() > 0
    labels, est, tru = s.state_check(sim, 20)
    assert len(labels) == est.size == tru.size and labels[-1] == "peak"
    print("  inference from context only (slow_state='estimate') independent of earlier years")


if __name__ == "__main__":
    torch.manual_seed(0)
    print("running SSM checks:")
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
    print("\nALL SSM TESTS PASSED")
