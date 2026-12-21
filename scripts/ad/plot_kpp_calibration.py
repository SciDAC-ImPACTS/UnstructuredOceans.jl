"""KPP calibration demo figure: loss and parameter error vs LBFGS iteration, and the
loss landscape with the optimizer paths.

python plot_kpp_calib.py <out dir> <tag> <fig path> [noise tag]
"""
import sys, csv, math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

out, tag, fig = sys.argv[1], sys.argv[2], sys.argv[3]
ntag = sys.argv[4] if len(sys.argv) > 4 else None
RI0, KB0 = 0.25, 1.0e-5
COL = {"A": "#257de0", "B": "#f47230", "C": "#00b894", "noise": "#6a4ce2"}
TXT, TXT2 = "#191919", "#666666"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": TXT2, "axes.labelcolor": TXT,
                     "xtick.color": TXT2, "ytick.color": TXT2, "axes.spines.top": False,
                     "axes.spines.right": False})


def read(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def runs(path, rename=None):
    d = {}
    for r in read(path):
        k = rename or r["start"]
        d.setdefault(k, []).append(r)
    return d


it = runs(f"{out}/kpp_calib_iters_{tag}.csv")
if ntag:
    it.update(runs(f"{out}/kpp_calib_iters_{ntag}.csv", rename="noise"))
grid = read(f"{out}/kpp_grid_{tag.split('_')[0]}.csv")

f, ax = plt.subplots(1, 3, figsize=(14, 4.2), gridspec_kw={"width_ratios": [1, 1, 1.05]})
for k, rs in it.items():
    n = [int(r["iter"]) for r in rs]
    J = [max(float(r["J"]), 1e-30) for r in rs]
    eR = [abs(float(r["errRi"])) for r in rs]
    eK = [abs(float(r["errKb"])) for r in rs]
    lab = f"start {k}" if k != "noise" else "A, noisy obs."
    ls = "-" if k != "noise" else (0, (4, 2))
    ax[0].semilogy(n, J, ls=ls, lw=2, color=COL[k], marker="o", ms=4, label=lab)
    ax[1].semilogy(n, [max(e, 1e-13) for e in eR], ls=ls, lw=2, color=COL[k], marker="o", ms=4)
    ax[1].semilogy(n, [max(e, 1e-13) for e in eK], ls=ls, lw=1.2, color=COL[k], marker="s", ms=3,
                   alpha=0.6)
ax[0].set_xlabel("LBFGS iteration")
ax[0].set_ylabel("loss J (mean squared misfit / σ²)")
ax[0].set_title("(a) loss", loc="left", color=TXT)
ax[0].legend(frameon=False, fontsize=9, loc="center left", bbox_to_anchor=(0.0, 0.42))
ax[1].set_xlabel("LBFGS iteration")
ax[1].set_ylabel("relative parameter error")
ax[1].set_title("(b) parameter error: Ri_c (●, bold), κ_b (■, thin)", loc="left", color=TXT)

# landscape
xs = sorted({float(r["logRi"]) for r in grid}); ys = sorted({float(r["logKb"]) for r in grid})
Z = np.full((len(ys), len(xs)), np.nan)
for r in grid:
    Z[ys.index(float(r["logKb"])), xs.index(float(r["logRi"]))] = float(r["J"])
RI = RI0 * np.exp(np.array(xs)); KB = KB0 * np.exp(np.array(ys))
lv = np.logspace(-4, math.log10(np.nanmax(Z)), 14)
cs = ax[2].contourf(RI, KB, np.maximum(Z, 1e-6), levels=lv, cmap="Greys",
                    norm=matplotlib.colors.LogNorm())
ax[2].contour(RI, KB, np.maximum(Z, 1e-6), levels=lv, colors="white", linewidths=0.4)
ax[2].set_xscale("log"); ax[2].set_yscale("log")
for k, rs in it.items():
    ax[2].plot([float(r["Ri"]) for r in rs], [float(r["Kb"]) for r in rs], marker="o", ms=3.5, lw=1.8,
               color=COL[k], mec="white", mew=0.6, ls="-" if k != "noise" else (0, (4, 2)))
ax[2].plot([RI0], [KB0], marker="*", ms=14, color="#ec4647", mec="white", ls="none", label="truth")
ax[2].set_xlabel("critical bulk Richardson number Ri_c")
ax[2].set_ylabel("background diffusivity κ_b (m²/s)")
ax[2].set_title("(c) loss landscape and LBFGS paths", loc="left", color=TXT)
cb = f.colorbar(cs, ax=ax[2], pad=0.02); cb.set_label("J")
ax[2].legend(frameon=True, loc="lower right", fontsize=9, facecolor="white", edgecolor="none")
tk = [0.1, 0.15, 0.2, 0.3, 0.5]
ax[2].set_xticks(tk); ax[2].set_xticklabels([f"{t:g}" for t in tk]); ax[2].minorticks_off()
ax[2].set_xlim(RI.min(), RI.max())
cb.set_ticks([1e-4, 1e-3, 1e-2, 1e-1, 1e0]); cb.minorticks_off()
f.tight_layout()
f.savefig(fig, dpi=200)
print("wrote", fig)
