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
PLOT_REGIONS = [0, 10, 20, 40]                        # indices into the tas / pr regions"""))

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

cells.append(md("## 3. Start-year robustness\nThe same run emulated from different start years (context = the years just before each start). The curves should follow the ESM wherever they overlap. The transformer version failed this test when started in 1900."))
cells.append(code("""starts, rob = z["robust_starts"], z["robust_annual"]          # (S, Nr, C, Y)
fig, ax = plt.subplots(figsize=(9, 3))
r = annual(ref[:, :n_tas]).mean(1)
ax.plot(years, r.T, color=REF, lw=0.6, alpha=0.4)
ax.plot(years, r.mean(0), color=REF, lw=1.8, label="ESM (mean of tas regions)")
shades = ["#257de0", "#6a4ce2", "#00b894", "#ee7fac"]
for c, st, e in zip(shades, starts, rob):
    m = e[:, :n_tas].mean(1)                                 # (Nr, Y), NaN before st
    ax.plot(years[st:], m[:, st:].T, color=c, lw=0.6, alpha=0.5)
    ax.plot(years[st:], m[:, st:].mean(0), color=c, lw=1.8, label=f"emulator from year {st}")
    ax.axvline(st, color=c, lw=0.8, ls="--")
ax.set(title="start-year robustness: mean over tas regions", xlabel="year index", ylabel="tas")
ax.legend(ncol=2); plt.show()"""))

cells.append(md("## 4. ESM embedding\nEvery non-overlapping `esm_ctx_years` chunk of a few runs per ESM, embedded by the context encoder and projected on its first two principal components. Training ESMs should form separate clusters. A held-out ESM should land in its own spot, ideally near the ESMs it resembles, rather than on top of one training ESM."))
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

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ssm_inference.ipynb")
nbf.write(nb, out)
print("wrote", out)
