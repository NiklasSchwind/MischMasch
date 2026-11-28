"""Builds ssm_inference.ipynb (kept as a script so the notebook is easy to
review and regenerate):  python notebooks/make_ssm_notebook.py"""

import os

import nbformat as nbf

md = nbf.v4.new_markdown_cell
code = nbf.v4.new_code_cell
cells = []

cells.append(md("""# MISCH-MASCH-SSM: inference & diagnostics

1. load a trained checkpoint and a test simulation,
2. emulate it from its own GMT (first years = real context),
3. plot GMT, regional annual means (tas, pr), monthly detail, seasonal cycle and ensemble spread against the ESM members,
4. **start-year robustness**: start the emulation at different points of the run (the 1850-vs-1900 test),
5. **ESM embedding**: do context embeddings cluster by ESM, and where does a held-out ESM land?

Edit the configuration cell, then *Run all*."""))

cells.append(code("""# ---------------- configuration ----------------
REPO        = ".."                                   # repo root (this notebook lives in notebooks/)
CKPT        = "/hdrive/all_users/schwind/MischMasch/models/ssm/best.pt"
DEVICE      = "cuda"                                 # falls back to CPU if no GPU
MODEL_ROOT  = "/projects/icigroup/CMIP6/cmip6-ng-inc-oceans"
MODEL       = "ACCESS-ESM1-5"                        # ESM to emulate (may be a held-out one)
SCENARIO    = "ssp245"
MEMBER      = 0                                      # which ESM member's GMT drives the emulation
N_MEMBERS   = 10                                     # emulated members
START_YEAR  = None                                   # first emulated year index; None = as early as possible
STEPS       = None                                   # DDIM steps; None = checkpoint default
SEED        = 0
PLOT_REGIONS = [0, 10, 20, 40]                       # indices into the tas / pr regions
START_YEARS = [None, 50, 100]                        # robustness test (None = earliest)
EMB_MODELS  = ["CanESM5", "ACCESS-ESM1-5", "MPI-ESM1-2-LR", "MIROC6", "IPSL-CM6A-LR"]
EMB_SCENARIO = "ssp245"                              # runs used for the embedding plot
EMB_MAX_RUNS = 3                                     # runs per ESM for the embedding plot"""))

cells.append(code("""import os, sys, time
sys.path.insert(0, os.path.abspath(REPO))
import numpy as np
import matplotlib.pyplot as plt
import torch

from misch_masch import evaluate
from misch_masch.ssm import SSMSampler
from run_ssm import load_one

# colours: emulator vs ESM reference (validated categorical slots 1 and 2)
EMU, REF, CTX = "#257de0", "#f47230", "#e6e6e6"
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#ececec", "grid.linewidth": 0.6,
                     "axes.titlesize": 10, "axes.labelsize": 9, "legend.fontsize": 8,
                     "legend.frameon": False})

def annual(x):
    \"\"\"(..., C, 12*Y) -> (..., C, Y) annual means.\"\"\"
    return x.reshape(*x.shape[:-1], x.shape[-1] // 12, 12).mean(-1)

def shade_context(ax, y0, y1):
    ax.axvspan(y0, y1, color=CTX, zorder=0, lw=0)
    ax.axvline(y1, color="#999999", lw=0.8, ls="--", zorder=1)"""))

cells.append(md("## 1. Checkpoint"))
cells.append(code("""dev = DEVICE if (DEVICE == "cpu" or torch.cuda.is_available()) else "cpu"
s = SSMSampler.from_checkpoint(CKPT, device=dev)
cfg = s.cfg
n_tas, n_pr = cfg.data.n_tas, cfg.data.n_pr
print(cfg.summary())
print("ESMs in checkpoint:", s.esm_names or "(none recorded)")
held_out = bool(s.esm_names) and MODEL not in s.esm_names.values()
esm_id = None if held_out or not s.esm_names else s.esm_id_of(MODEL)
if held_out and cfg.model.esm_mode != "context":
    raise ValueError(f"{MODEL} was not trained on and esm_mode={cfg.model.esm_mode!r} needs an id")
print(f"emulating {MODEL} ({'HELD OUT -- embedding from context only' if held_out else f'esm_id {esm_id}'})")

try:                                    # 58 regions = AR6 'all' (land + ocean), if regionmask is there
    import regionmask
    _r = regionmask.defined_regions.ar6.all
    REGION = list(_r.abbrevs) if len(_r.abbrevs) == n_tas else None
except Exception:
    REGION = None
rname = lambda i: REGION[i] if REGION else f"region {i}"   # assumes regionmask order"""))

cells.append(md("## 2. Reference simulations and emulation"))
cells.append(code("""first = max(cfg.data.ctx_years, cfg.data.esm_ctx_years if cfg.model.esm_mode != "none" else 0)
refs = load_one(MODEL, SCENARIO, MODEL_ROOT, 12 * (first + 1), None)
assert refs, f"no data for {MODEL}/{SCENARIO}"
sim = refs[MEMBER]
T = sim.shape[1]; Y = T // 12
start = first if START_YEAR is None else START_YEAR
print(f"{len(refs)} reference members, {Y} years; context = years {start - cfg.data.ctx_years}..{start - 1}, "
      f"emulating years {start}..{Y - 1}")

t0 = time.time()
ens = s.emulate_sim(sim, start_year=start, n_members=N_MEMBERS, esm_id=esm_id, steps=STEPS,
                    seed=SEED, progress=True)
print(f"{N_MEMBERS} members x {Y - start} years in {time.time() - t0:.1f}s")

# full-length arrays: real context years + emulated years (same layout as the references)
emu = np.repeat(sim[None, 1:], N_MEMBERS, axis=0).astype(np.float32)
emu[:, :, 12 * start:] = ens
ref = np.stack([r[1:, :T] for r in refs if r.shape[1] >= T])
years = np.arange(Y)
PR = 86400.0                                     # kg m-2 s-1 -> mm/day"""))

cells.append(code("""fig, ax = plt.subplots(figsize=(8, 2.6))
for r in refs:
    ax.plot(np.arange(r.shape[1] // 12), r[0, ::12], color=REF, lw=0.8, alpha=0.5)
ax.plot(years, sim[0, ::12], color="#191919", lw=1.6, label=f"driving GMT (member {MEMBER})")
shade_context(ax, start - cfg.data.ctx_years, start)
ax.set(title=f"{MODEL} {SCENARIO}: GMT (grey = real context)", xlabel="year index", ylabel="GMT")
ax.legend(); plt.show()"""))

cells.append(md("### Regional annual means\nThin lines = members, thick = ensemble mean. Blue = emulator, orange = ESM members (different internal variability, same forcing)."))
cells.append(code("""def regional_panel(var):
    off, n, scale, unit = (0, n_tas, 1.0, "tas") if var == "tas" else (n_tas, n_pr, PR, "pr [mm/day]")
    fig, axes = plt.subplots(1, len(PLOT_REGIONS), figsize=(3.2 * len(PLOT_REGIONS), 2.8), sharex=True)
    for ax, i in zip(np.atleast_1d(axes), PLOT_REGIONS):
        e, r = annual(emu[:, off + i]) * scale, annual(ref[:, off + i]) * scale
        ax.plot(years, r.T, color=REF, lw=0.6, alpha=0.45)
        ax.plot(years[start:], e[:, start:].T, color=EMU, lw=0.6, alpha=0.45)
        ax.plot(years, r.mean(0), color=REF, lw=1.8, label="ESM")
        ax.plot(years[start:], e[:, start:].mean(0), color=EMU, lw=1.8, label="emulator")
        shade_context(ax, start - cfg.data.ctx_years, start)
        ax.set(title=f"{var} {rname(i)}", xlabel="year index")
    np.atleast_1d(axes)[0].set_ylabel(unit); np.atleast_1d(axes)[0].legend()
    fig.tight_layout(); plt.show()

regional_panel("tas")
regional_panel("pr")"""))

cells.append(md("### Monthly detail around the start of the emulation\nThe seam between the real context and the first generated years should be invisible."))
cells.append(code("""i = PLOT_REGIONS[0]
a, b = max(0, start - 8), min(Y, start + 12)
mon = np.arange(12 * a, 12 * b) / 12
fig, ax = plt.subplots(figsize=(9, 2.8))
ax.plot(mon, sim[1 + i, 12 * a:12 * b], color=REF, lw=1.2, label=f"ESM member {MEMBER}")
for m in range(min(2, N_MEMBERS)):
    ax.plot(mon[(mon >= start)], emu[m, i, 12 * start:12 * b], color=EMU, lw=1.0,
            alpha=1.0 if m == 0 else 0.55, label="emulator" if m == 0 else None)
shade_context(ax, a, start)
ax.set(title=f"monthly tas {rname(i)}", xlabel="year index", ylabel="tas"); ax.legend()
plt.show()"""))

cells.append(md("### Seasonal cycle and ensemble spread (emulated period)"))
cells.append(code("""late = slice(12 * max(start, Y - 20), 12 * Y)
fig, axes = plt.subplots(1, len(PLOT_REGIONS), figsize=(3.2 * len(PLOT_REGIONS), 2.6), sharex=True)
for ax, i in zip(np.atleast_1d(axes), PLOT_REGIONS):
    se = emu[:, i, late].reshape(N_MEMBERS, -1, 12).mean(1)
    sr = ref[:, i, late].reshape(ref.shape[0], -1, 12).mean(1)
    ax.plot(range(1, 13), sr.mean(0), color=REF, lw=1.8, marker="o", ms=4, label="ESM")
    ax.plot(range(1, 13), se.mean(0), color=EMU, lw=1.8, marker="o", ms=4, label="emulator")
    ax.set(title=f"tas {rname(i)}, last 20 yr", xlabel="month")
np.atleast_1d(axes)[0].legend(); fig.tight_layout(); plt.show()

def spread(x):          # across-member std of annual means, averaged over regions
    return annual(x).std(0).mean(0)
fig, axes = plt.subplots(1, 2, figsize=(9, 2.6))
for ax, (off, n, lab) in zip(axes, [(0, n_tas, "tas"), (n_tas, n_pr, "pr")]):
    if ref.shape[0] > 1:
        ax.plot(years, spread(ref[:, off:off + n]), color=REF, lw=1.4, label=f"ESM ({ref.shape[0]} members)")
    ax.plot(years[start:], spread(emu[:, off:off + n])[start:], color=EMU, lw=1.4,
            label=f"emulator ({N_MEMBERS} members)")
    shade_context(ax, start - cfg.data.ctx_years, start)
    ax.set(title=f"ensemble spread, {lab} (mean over regions)", xlabel="year index")
axes[0].legend(); fig.tight_layout(); plt.show()"""))

cells.append(code("""# summary diagnostics on the emulated period (see misch_masch/evaluate.py)
evaluate.report(emu[:, :, 12 * start:], ref[:, :, 12 * start:], n_tas,
                gmt_monthly=sim[0, 12 * start:])"""))

cells.append(md("## 3. Start-year robustness\nSame scenario, emulation started at different points of the run (context = the years just before). Curves should agree with the ESM wherever they overlap — this is the test the transformer version failed when starting in 1900."))
cells.append(code("""i = PLOT_REGIONS[0]
starts = sorted({first if s0 is None else s0 for s0 in START_YEARS if (s0 or first) < Y - 5})
fig, ax = plt.subplots(figsize=(9, 3))
ax.plot(years, annual(ref[:, :n_tas]).mean(1).T, color=REF, lw=0.6, alpha=0.4)
ax.plot(years, annual(ref[:, :n_tas]).mean((0, 1)), color=REF, lw=1.8, label="ESM (mean of tas regions)")
shades = ["#257de0", "#6a4ce2", "#00b894", "#ee7fac"]
for c, st in zip(shades, starts):
    e = s.emulate_sim(sim, start_year=st, n_members=4, esm_id=esm_id, steps=STEPS, seed=SEED, progress=False)
    m = annual(e[:, :n_tas]).mean(1)
    ax.plot(years[st:], m.T, color=c, lw=0.6, alpha=0.5)
    ax.plot(years[st:], m.mean(0), color=c, lw=1.8, label=f"emulator from year {st}")
    ax.axvline(st, color=c, lw=0.8, ls="--")
ax.set(title="start-year robustness: mean over tas regions", xlabel="year index", ylabel="tas")
ax.legend(ncol=2); plt.show()"""))

cells.append(md("## 4. ESM embedding\nEvery non-overlapping `esm_ctx_years` chunk of a few runs per ESM is embedded with the context encoder and projected on its first two principal components. Training ESMs should form separate clusters; a held-out ESM should land in its own spot (ideally near the ESMs it resembles) rather than on top of one training ESM."))
cells.append(code("""if s.model.ctx_encoder is None:
    print(f"esm_mode={cfg.model.esm_mode!r}: no context encoder, nothing to show")
else:
    emb, lab = [], []
    for mname in EMB_MODELS:
        runs = load_one(mname, EMB_SCENARIO, MODEL_ROOT, 12 * cfg.data.esm_ctx_years, EMB_MAX_RUNS)
        for r in runs:
            e = s.embed(r)
            emb.append(e); lab += [mname] * len(e)
    emb, lab = np.concatenate(emb), np.asarray(lab)
    X = emb - emb.mean(0)
    _, sv, Vt = np.linalg.svd(X, full_matrices=False)
    P = X @ Vt[:2].T
    ev = sv ** 2 / (sv ** 2).sum()
    palette = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
    markers = ["o", "s", "^", "D", "v", "P", "X", "*"]
    fig, ax = plt.subplots(figsize=(6.5, 5))
    for k, mname in enumerate(dict.fromkeys(lab)):
        sel = lab == mname
        trained = mname in (s.esm_names or {}).values()
        ax.scatter(P[sel, 0], P[sel, 1], s=22, color=palette[k % 8], marker=markers[k % 8],
                   edgecolor="white", linewidth=0.6, alpha=0.85 if trained else 1.0,
                   label=mname + ("" if trained or not s.esm_names else "  (held out)"))
        cx, cy = P[sel].mean(0)
        ax.annotate(mname, (cx, cy), fontsize=8, color="#191919", ha="center", va="bottom",
                    xytext=(0, 6), textcoords="offset points")
    ax.set(title="context embeddings (PCA)", xlabel=f"PC1 ({ev[0]:.0%})", ylabel=f"PC2 ({ev[1]:.0%})")
    ax.legend(loc="best"); plt.show()

    # nearest-centroid check: how often is a chunk closest to its own ESM's centroid?
    names = list(dict.fromkeys(lab))
    cent = np.stack([emb[lab == n].mean(0) for n in names])
    nearest = np.asarray(names)[np.argmin(((emb[:, None] - cent[None]) ** 2).sum(-1), 1)]
    for n in names:
        print(f"{n:<16s} chunks nearest to own centroid: {np.mean(nearest[lab == n] == n):.0%}")
    if s.model.esm_classifier is not None:
        print("\\nidentity head on the pooled context of each ESM's first run:")
        for mname in EMB_MODELS:
            runs = load_one(mname, EMB_SCENARIO, MODEL_ROOT, 12 * cfg.data.esm_ctx_years, 1)
            if runs:
                p = s.predict_esm(runs[0])
                top = max(p, key=p.get)
                print(f"  {mname:<16s} -> {top} ({p[top]:.0%})")"""))

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ssm_inference.ipynb")
nbf.write(nb, out)
print("wrote", out)
