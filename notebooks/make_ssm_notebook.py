"""Builds ssm_inference.ipynb (kept as a script so the notebook is easy to
review and regenerate):  python notebooks/make_ssm_notebook.py

The notebook only READS the results written by ``infer_ssm.py``; it runs no
model and needs no GPU."""

import os

import nbformat as nbf

md = nbf.v4.new_markdown_cell
code = nbf.v4.new_code_cell
cells = []

cells.append(md("""# MISCH-MASCH-SSM: inference diagnostics

Reads the output of `infer_ssm.py` (run it after training, e.g. at the end of the SLURM job) and plots

1. an overview of all ESMs (mean over tas regions, emulator vs ESM),
2. for one ESM: GMT, regional annual means (tas, pr), monthly detail at the start of the emulation, seasonal cycle, ensemble spread, `evaluate.report`,
3. **start-year robustness**: the same run emulated from different start years (the 1850-vs-1900 test),
4. **ESM embedding**: do context embeddings cluster by ESM, and where does a held-out ESM land?

Set `RESULTS` and `MODEL` below, then *Run all*. No model is run here."""))

cells.append(code("""# ---------------- configuration ----------------
REPO         = ".."                                   # repo root (for misch_masch.evaluate)
RESULTS      = "/hdrive/all_users/schwind/MischMasch/models/ssm_5esm/inference"
MODEL        = "ACCESS-ESM1-5"                        # ESM to look at in detail
PLOT_REGIONS = [0, 10, 20, 40]                        # indices into the tas / pr regions
TREND_START  = 165                                    # first year of the trend period (165 = 2015 for runs from 1850)
SMOOTH       = 11                                     # running-mean window (years) for the path-dependence plots
# runs to compare on regional trends. Values: an infer_ssm.py output directory,
# or an emuvaluate-style *_emulated.npy (old model; *_reference.npy next to it is used)
COMPARE = {
    # "SSM ACCESS-only (best)":   "/hdrive/all_users/schwind/MischMasch/models/ssm_access/inference",
    # "SSM ACCESS-only (phase 1)": "/hdrive/all_users/schwind/MischMasch/models/ssm_access/inference_phase1",
    # "old transformer":           "/hdrive/all_users/schwind/MischMasch/test_data/ssp126_emulated.npy",
}"""))

cells.append(code("""import json, os, sys
sys.path.insert(0, os.path.abspath(REPO))
import numpy as np
import matplotlib.pyplot as plt
from misch_masch import evaluate

meta = json.load(open(os.path.join(RESULTS, "meta.json")))
SCENARIO = meta["scenario"]
print(f"checkpoint : {meta['checkpoint']}")
print(f"scenario   : {SCENARIO}, driving member {meta['member']}, {meta['n_members']} emulated "
      f"members, {meta['steps']} DDIM steps")
print(f"trained on : {meta['trained_esms']}")
print(f"available  : {[k for k in meta['files'] if k != 'embeddings']}")

def load(model):
    z = np.load(os.path.join(RESULTS, meta["files"][model]))
    return {k: z[k] for k in z.files}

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
    ax.axvline(y1, color="#999999", lw=0.8, ls="--", zorder=1)

PR = 86400.0                                     # kg m-2 s-1 -> mm/day"""))

cells.append(md("## 1. Overview: all ESMs\nMean over all tas regions, annual. Thin = members, thick = ensemble mean; grey = real context."))
cells.append(code("""models = [k for k in meta["files"] if k != "embeddings"]
fig, axes = plt.subplots(1, len(models), figsize=(3.2 * len(models), 2.8), squeeze=False)
for ax, m in zip(axes[0], models):
    z = load(m); n_tas, st, ctx = int(z["n_tas"]), int(z["start"]), int(z["ctx_years"])
    r, e = annual(z["ref"][:, :n_tas]).mean(1), annual(z["emu"][:, :n_tas]).mean(1)
    yrs = np.arange(r.shape[-1])
    ax.plot(yrs, r.T, color=REF, lw=0.5, alpha=0.35)
    ax.plot(yrs[st:], e[:, st:].T, color=EMU, lw=0.5, alpha=0.35)
    ax.plot(yrs, r.mean(0), color=REF, lw=1.8, label="ESM")
    ax.plot(yrs[st:], e[:, st:].mean(0), color=EMU, lw=1.8, label="emulator")
    shade_context(ax, st - ctx, st)
    ax.set(title=m + ("  (held out)" if bool(z["held_out"]) else ""), xlabel="year index")
axes[0, 0].set_ylabel("tas, mean over regions"); axes[0, 0].legend()
fig.tight_layout(); plt.show()"""))

cells.append(md("## 2. One ESM in detail"))
cells.append(code("""z = load(MODEL)
sim, ref, emu = z["sim"], z["ref"], z["emu"]
n_tas, n_pr = int(z["n_tas"]), int(z["n_pr"])
start, ctx = int(z["start"]), int(z["ctx_years"])
N, T = emu.shape[0], emu.shape[-1]; Y = T // 12
years = np.arange(Y)
print(f"{MODEL}{' (HELD OUT)' if bool(z['held_out']) else ''}: {ref.shape[0]} reference members, "
      f"{N} emulated, {Y} years, context years {start - ctx}..{start - 1}, emulation took "
      f"{float(z['seconds']):.0f}s")

try:                                    # 58 regions = AR6 'all' (land + ocean), if regionmask is there
    import regionmask
    _r = regionmask.defined_regions.ar6.all
    REGION = list(_r.abbrevs) if len(_r.abbrevs) == n_tas else None
except Exception:
    REGION = None
rname = lambda i: REGION[i] if REGION else f"region {i}"   # assumes regionmask order

fig, ax = plt.subplots(figsize=(8, 2.6))
ax.plot(years, sim[0, ::12], color="#191919", lw=1.6, label=f"driving GMT (member {meta['member']})")
shade_context(ax, start - ctx, start)
ax.set(title=f"{MODEL} {SCENARIO}: GMT (grey = real context)", xlabel="year index", ylabel="GMT")
ax.legend(); plt.show()"""))

cells.append(md("### Regional annual means\nBlue = emulator, orange = ESM members (same forcing, different internal variability)."))
cells.append(code("""def regional_panel(var):
    off, scale, unit = (0, 1.0, "tas") if var == "tas" else (n_tas, PR, "pr [mm/day]")
    fig, axes = plt.subplots(1, len(PLOT_REGIONS), figsize=(3.2 * len(PLOT_REGIONS), 2.8),
                             sharex=True, squeeze=False)
    for ax, i in zip(axes[0], PLOT_REGIONS):
        e, r = annual(emu[:, off + i]) * scale, annual(ref[:, off + i]) * scale
        ax.plot(years, r.T, color=REF, lw=0.6, alpha=0.45)
        ax.plot(years[start:], e[:, start:].T, color=EMU, lw=0.6, alpha=0.45)
        ax.plot(years, r.mean(0), color=REF, lw=1.8, label="ESM")
        ax.plot(years[start:], e[:, start:].mean(0), color=EMU, lw=1.8, label="emulator")
        shade_context(ax, start - ctx, start)
        ax.set(title=f"{var} {rname(i)}", xlabel="year index")
    axes[0, 0].set_ylabel(unit); axes[0, 0].legend()
    fig.tight_layout(); plt.show()

regional_panel("tas")
regional_panel("pr")"""))

cells.append(md("### Monthly detail around the start of the emulation\nThe seam between the real context and the first generated years should be invisible."))
cells.append(code("""i = PLOT_REGIONS[0]
a, b = max(0, start - 8), min(Y, start + 12)
mon = np.arange(12 * a, 12 * b) / 12
fig, ax = plt.subplots(figsize=(9, 2.8))
ax.plot(mon, sim[1 + i, 12 * a:12 * b], color=REF, lw=1.2, label=f"ESM member {meta['member']}")
for m in range(min(2, N)):
    ax.plot(mon[mon >= start], emu[m, i, 12 * start:12 * b], color=EMU, lw=1.0,
            alpha=1.0 if m == 0 else 0.55, label="emulator" if m == 0 else None)
shade_context(ax, a, start)
ax.set(title=f"monthly tas {rname(i)}", xlabel="year index", ylabel="tas"); ax.legend()
plt.show()"""))

cells.append(md("### Seasonal cycle and ensemble spread"))
cells.append(code("""late = slice(12 * max(start, Y - 20), 12 * Y)
fig, axes = plt.subplots(1, len(PLOT_REGIONS), figsize=(3.2 * len(PLOT_REGIONS), 2.6),
                         sharex=True, squeeze=False)
for ax, i in zip(axes[0], PLOT_REGIONS):
    se = emu[:, i, late].reshape(N, -1, 12).mean(1)
    sr = ref[:, i, late].reshape(ref.shape[0], -1, 12).mean(1)
    ax.plot(range(1, 13), sr.mean(0), color=REF, lw=1.8, marker="o", ms=4, label="ESM")
    ax.plot(range(1, 13), se.mean(0), color=EMU, lw=1.8, marker="o", ms=4, label="emulator")
    ax.set(title=f"tas {rname(i)}, last 20 yr", xlabel="month")
axes[0, 0].legend(); fig.tight_layout(); plt.show()

def spread(x):          # across-member std of annual means, averaged over regions
    return annual(x).std(0).mean(0)
fig, axes = plt.subplots(1, 2, figsize=(9, 2.6))
for ax, (off, n, lab) in zip(axes, [(0, n_tas, "tas"), (n_tas, n_pr, "pr")]):
    if ref.shape[0] > 1:
        ax.plot(years, spread(ref[:, off:off + n]), color=REF, lw=1.4, label=f"ESM ({ref.shape[0]} members)")
    ax.plot(years[start:], spread(emu[:, off:off + n])[start:], color=EMU, lw=1.4,
            label=f"emulator ({N} members)")
    shade_context(ax, start - ctx, start)
    ax.set(title=f"ensemble spread, {lab} (mean over regions)", xlabel="year index")
axes[0].legend(); fig.tight_layout(); plt.show()"""))

cells.append(code("""# summary diagnostics on the emulated period (see misch_masch/evaluate.py)
evaluate.report(emu[:, :, 12 * start:], ref[:, :, 12 * start:], n_tas,
                gmt_monthly=sim[0, 12 * start:])"""))

cells.append(md("""### Regional trends
Linear trend per region over the trend period, emulator ensemble mean vs ESM ensemble mean. The slope of the fit says whether the emulator damps (< 1) or amplifies (> 1) the forced trends. If the run was emulated with `--rnn-teacher-forcing`, the same is shown with the RNN reading the real years. If the model has a forced-mean head, its trend is shown too."""))
cells.append(code("""def trends(x, y0, y1):
    \"\"\"Per-region linear trend (per century) of annual means over years y0..y1-1.\"\"\"
    a = annual(x)[..., y0:y1]
    t = np.arange(a.shape[-1]) - (a.shape[-1] - 1) / 2
    return 100 * (a * t).sum(-1) / (t ** 2).sum()

def trend_stats(e, r):
    rmse = float(np.sqrt(np.mean((e - r) ** 2)))
    slope = float((e * r).sum() / (r * r).sum())
    corr = float(np.corrcoef(e, r)[0, 1])
    return rmse, slope, corr

y0, y1 = max(TREND_START, start), Y
variants = {"emulator": emu}
if "emu_tf" in z: variants["RNN reads real years"] = z["emu_tf"]
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for ax, (off, n, lab, sc) in zip(axes, [(0, n_tas, "tas [K/century]", 1.0),
                                        (n_tas, n_pr, "pr [mm/day/century]", PR)]):
    r = trends(ref[:, off:off + n].mean(0), y0, y1) * sc
    lim = [r.min(), r.max()]
    for (name, x), c, mk in zip(variants.items(), [EMU, "#6a4ce2"], ["o", "^"]):
        e = trends(x[:, off:off + n].mean(0), y0, y1) * sc
        rm, sl, co = trend_stats(e, r)
        ax.scatter(r, e, s=18, color=c, marker=mk, edgecolor="white", linewidth=0.5,
                   label=f"{name}: rmse {rm:.3g}, slope {sl:.2f}, r {co:.2f}")
        lim = [min(lim[0], e.min()), max(lim[1], e.max())]
    if "forced" in z:
        e = trends(z["forced"][off:off + n][None].mean(0), y0, y1) * sc
        rm, sl, co = trend_stats(e, r)
        ax.scatter(r, e, s=14, color="#00b894", marker="s", edgecolor="white", linewidth=0.5,
                   label=f"forced-mean head: rmse {rm:.3g}, slope {sl:.2f}")
        lim = [min(lim[0], e.min()), max(lim[1], e.max())]
    ax.plot(lim, lim, color="#999999", lw=0.8, ls="--")
    ax.set(title=f"regional trends, years {y0}-{y1 - 1}", xlabel=f"ESM {lab}", ylabel=f"emulator {lab}")
    ax.legend(loc="upper left")
fig.tight_layout(); plt.show()"""))

cells.append(md("""### Path dependence
Each region's annual value (running mean over `SMOOTH` years) plotted against GMT (smoothed the same way). The warming and cooling branches of an overshoot only coincide if the response has no path dependence; the emulator's loops should match the ESM's."""))
cells.append(code("""def smooth(a, w=SMOOTH):
    k = np.ones(w) / w
    return np.apply_along_axis(lambda v: np.convolve(v, k, mode="valid"), -1, a)

g = smooth(sim[0, ::12])
fig, axes = plt.subplots(2, len(PLOT_REGIONS), figsize=(3.2 * len(PLOT_REGIONS), 5.6), squeeze=False)
for row, (off, sc, lab) in enumerate([(0, 1.0, "tas"), (n_tas, PR, "pr [mm/day]")]):
    for ax, i in zip(axes[row], PLOT_REGIONS):
        r = smooth(annual(ref[:, off + i]).mean(0)) * sc
        e = smooth(annual(emu[:, off + i]).mean(0)) * sc
        s0 = max(start, TREND_START) - SMOOTH // 2
        ax.plot(g[s0:], r[s0:], color=REF, lw=1.6, label="ESM")
        ax.plot(g[s0:], e[s0:], color=EMU, lw=1.6, label="emulator")
        ax.scatter([g[-1]], [r[-1]], color=REF, s=14); ax.scatter([g[-1]], [e[-1]], color=EMU, s=14)
        ax.set(title=f"{lab.split()[0]} {rname(i)}", xlabel="GMT (smoothed)")
    axes[row, 0].set_ylabel(lab)
axes[0, 0].legend(); fig.tight_layout(); plt.show()"""))

cells.append(md("""## 3. Start-year robustness
The same run emulated from different start years (context = the years just before each start). Solid lines: slow states from the run's GMT history. Dashed lines (models trained with history truncation): history **unknown**, so the slow states are estimated from the 19 context years only, which is the true "start from anywhere" test. All curves should follow the ESM wherever they overlap. The transformer version failed this test when started in 1900."""))
cells.append(code("""starts, rob = z["robust_starts"], z["robust_annual"]          # (S, Nr, C, Y)
fig, ax = plt.subplots(figsize=(9, 3))
r = annual(ref[:, :n_tas]).mean(1)
ax.plot(years, r.T, color=REF, lw=0.6, alpha=0.4)
ax.plot(years, r.mean(0), color=REF, lw=1.8, label="ESM (mean of tas regions)")
shades = ["#257de0", "#6a4ce2", "#00b894", "#ee7fac"]
for c, st, e in zip(shades, starts, rob):
    m = e[:, :n_tas].mean(1)                                 # (Nr, Y), NaN before st
    ax.plot(years[st:], m[:, st:].T, color=c, lw=0.6, alpha=0.5)
    ax.plot(years[st:], m[:, st:].mean(0), color=c, lw=1.8, label=f"from year {st} (history)")
    ax.axvline(st, color=c, lw=0.8, ls=":")
if "robust_annual_estimate" in z:
    for c, st, e in zip(shades, starts, z["robust_annual_estimate"]):
        m = e[:, :n_tas].mean(1)
        ax.plot(years[st:], m[:, st:].mean(0), color=c, lw=1.6, ls="--",
                label=f"from year {st} (history unknown)")
ax.set(title="start-year robustness: mean over tas regions", xlabel="year index", ylabel="tas")
ax.legend(ncol=2); plt.show()

if "state_est" in z:
    print("slow-state estimator (from the 19 context years) vs truth, physical GMT units:")
    labs = [str(l) for l in z["state_labels"]]
    print(f"{'start':>6s} " + " ".join(f"{l:>15s}" for l in labs))
    for st, est, tru in zip(starts, z["state_est"], z["state_true"]):
        print(f"{st:6d} " + " ".join(f"{a_:7.3f}/{b_:7.3f}" for a_, b_ in zip(est, tru)))
    print("(estimate/truth)")"""))

cells.append(md("""## 4. Comparing runs
Regional-trend error of several runs, e.g. the ACCESS-only SSM, its phase-1 checkpoint and the old transformer model (entries in `COMPARE`). Lower RMSE is better. A slope near 1 means forced trends are neither damped nor amplified."""))
cells.append(code("""def load_run(path, model=MODEL):
    \"\"\"-> (emulated (N, C, T), reference (R, C, T), first emulated year).\"\"\"
    if path.endswith(".npy"):
        e = list(np.load(path, allow_pickle=True)); r = list(np.load(path.replace("_emulated", "_reference"), allow_pickle=True))
        T_ = min(a.shape[1] for a in e + r)
        return (np.stack([a[1:, :T_] for a in e]), np.stack([a[1:, :T_] for a in r]), 0)
    m = json.load(open(os.path.join(path, "meta.json")))
    zz = np.load(os.path.join(path, m["files"][model]))
    return zz["emu"], zz["ref"], int(zz["start"])

runs = {"this run": (emu, ref, start)}
for name, path in COMPARE.items():
    try:
        runs[name] = load_run(path)
    except Exception as ex:
        print(f"[skip] {name}: {ex}")
if len(runs) > 1:
    rows = []
    for name, (e_, r_, st_) in runs.items():
        Y_ = min(e_.shape[-1], r_.shape[-1]) // 12
        a, b = max(TREND_START, st_), Y_
        res = [name]
        for off, n, sc in [(0, n_tas, 1.0), (n_tas, n_pr, PR)]:
            res += trend_stats(trends(e_[:, off:off + n, :12 * Y_].mean(0), a, b) * sc,
                               trends(r_[:, off:off + n, :12 * Y_].mean(0), a, b) * sc)
        rows.append(res)
    print(f"{'run':<34s} {'tas rmse':>9s} {'slope':>6s} {'r':>5s}   {'pr rmse':>9s} {'slope':>6s} {'r':>5s}")
    for r_ in rows:
        print(f"{r_[0]:<34s} {r_[1]:9.3f} {r_[2]:6.2f} {r_[3]:5.2f}   {r_[4]:9.4f} {r_[5]:6.2f} {r_[6]:5.2f}")
    fig, axes = plt.subplots(1, 2, figsize=(9, 0.5 + 0.45 * len(rows)))
    for ax, col, lab in zip(axes, [1, 4], ["tas trend RMSE [K/century]", "pr trend RMSE [mm/day/century]"]):
        ax.barh([r_[0] for r_ in rows], [r_[col] for r_ in rows], color=EMU, height=0.6)
        ax.invert_yaxis(); ax.set(xlabel=lab); ax.grid(axis="y", visible=False)
    axes[1].set_yticklabels([]); fig.tight_layout(); plt.show()
else:
    print("add runs to COMPARE in the configuration cell to compare them")"""))

cells.append(md("## 5. ESM embedding\nEvery non-overlapping `esm_ctx_years` chunk of a few runs per ESM, embedded by the context encoder and projected on its first two principal components. Training ESMs should form separate clusters. A held-out ESM should land in its own spot, ideally near the ESMs it resembles, rather than on top of one training ESM."))
cells.append(code("""if "embeddings" not in meta["files"]:
    print("no embeddings saved (esm_mode without context encoder?)")
else:
    ze = np.load(os.path.join(RESULTS, meta["files"]["embeddings"]))
    emb, lab = ze["emb"], ze["label"]
    trained = set(meta["trained_esms"])
    X = emb - emb.mean(0)
    _, sv, Vt = np.linalg.svd(X, full_matrices=False)
    P = X @ Vt[:2].T
    ev = sv ** 2 / (sv ** 2).sum()
    palette = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
    markers = ["o", "s", "^", "D", "v", "P", "X", "*"]
    names = list(dict.fromkeys(lab.tolist()))
    fig, ax = plt.subplots(figsize=(6.5, 5))
    for k, n in enumerate(names):
        sel = lab == n
        ax.scatter(P[sel, 0], P[sel, 1], s=22, color=palette[k % 8], marker=markers[k % 8],
                   edgecolor="white", linewidth=0.6,
                   label=n + ("" if n in trained or not trained else "  (held out)"))
        cx, cy = P[sel].mean(0)
        ax.annotate(n, (cx, cy), fontsize=8, color="#191919", ha="center", va="bottom",
                    xytext=(0, 6), textcoords="offset points")
    ax.set(title="context embeddings (PCA)", xlabel=f"PC1 ({ev[0]:.0%})", ylabel=f"PC2 ({ev[1]:.0%})")
    ax.legend(loc="best"); plt.show()

    cent = np.stack([emb[lab == n].mean(0) for n in names])
    nearest = np.asarray(names)[np.argmin(((emb[:, None] - cent[None]) ** 2).sum(-1), 1)]
    for n in names:
        print(f"{n:<16s} chunks nearest to own centroid: {np.mean(nearest[lab == n] == n):.0%}")
    if meta["identity_head"]:
        print("\\nidentity head on the pooled context of each ESM's first run:")
        for n, p in meta["identity_head"].items():
            top = max(p, key=p.get)
            print(f"  {n:<16s} -> {top} ({p[top]:.0%})")"""))

cells.append(md("## 6. New ESMs sampled from the prior\nOnly for a gaussian ESM latent emulated with `--prior-samples K`: each thin line is a NEW ESM drawn from the prior, driven by the same GMT and context. They should spread across the range of the training ESMs, neither collapsing onto one nor leaving it."))
cells.append(code("""if "emu_prior" not in z:
    print("no prior samples saved (needs esm_latent='gaussian' and infer_ssm.py --prior-samples K)")
else:
    fig, ax = plt.subplots(figsize=(9, 3))
    for m in models:
        zm = load(m)
        r = annual(zm["ref"][:, :n_tas]).mean((0, 1))
        ax.plot(np.arange(r.size), r, color=REF, lw=1.0, alpha=0.6)
    pr_ = annual(z["emu_prior"][:, :n_tas]).mean(1)
    ax.plot(years[start:], pr_[:, start:].T, color=EMU, lw=0.8, alpha=0.7)
    ax.plot([], [], color=REF, label="training ESMs (ensemble means)")
    ax.plot([], [], color=EMU, label=f"{pr_.shape[0]} prior-sampled ESMs")
    ax.set(title="mean over tas regions", xlabel="year index", ylabel="tas"); ax.legend()
    plt.show()"""))

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ssm_inference.ipynb")
nbf.write(nb, out)
print("wrote", out)
