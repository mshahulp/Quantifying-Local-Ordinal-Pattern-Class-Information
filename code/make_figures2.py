"""Extra manuscript figures (review round): method schematic, delay heatmap, synthetic validation panels."""
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150})
BLUE, ORANGE, GREEN, VERM, GREY = "#0072B2", "#E69F00", "#009E73", "#D55E00", "#7f7f7f"

# ---- schematic
fig, ax = plt.subplots(figsize=(6.6, 2.5)); ax.axis("off"); ax.set_xlim(0, 100); ax.set_ylim(0, 40)
def box(x, y, w, h, t, fc="#ffffff"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1", fc=fc, ec="black", lw=.8)); ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=6.8)
def arr(x1, y1, x2, y2): ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=7, lw=.8, color="black"))
box(1, 15, 17, 11, "Labelled series\n(train + test\npooled)")
box(26, 25, 20, 11, "Real series\nordinal patterns\n(d = 4, delay $\\tau$)", "#e8f1f8")
box(26, 8, 20, 11, "B = 200 within-series\nshuffles, then the\nsame patterns", "#fdf0d5")
box(54, 25, 17, 11, "$I_{real}$ = I(class;\npattern), bits", "#e8f1f8")
box(54, 8, 17, 11, "$I_{shuf}$ (mean of B)\n= estimation bias", "#fdf0d5")
box(76, 12, 22, 17, "score =\n$I_{real}$ $-$ $I_{shuf}$\n\nlabel-permutation p\n(raw $I_{real}$;\nBH per delay)", "#e3f4ee")
arr(18, 22, 26, 29); arr(18, 19, 26, 14); arr(46, 30.5, 54, 30.5); arr(46, 13.5, 54, 13.5); arr(71, 30, 76, 25); arr(71, 14, 76, 17)
ax.text(1, 1, "Miller-Madow entropy estimates; random tie-breaking; windows with equal values get a random pattern.", fontsize=6, color=GREY)
fig.savefig("fig/fig_method.png", dpi=300, bbox_inches="tight"); plt.close(fig)

# ---- heatmap + distribution
L = pd.read_csv("fig/long.csv"); L = L[(L.d == 4) & (L.ties == "random") & (L.group == "main")].drop_duplicates(["dataset", "tau"])
W = L.pivot(index="dataset", columns="tau", values="score_mm")[[1, 2, 4, 8, 16, 32]]
top = W.assign(m=W.max(axis=1)).sort_values("m", ascending=False).head(30).drop(columns="m")
fig, (a, b) = plt.subplots(1, 2, figsize=(6.8, 4.6), gridspec_kw={"width_ratios": [1.15, 1]})
im = a.imshow(np.log10(np.maximum(top.values, 1e-3)), aspect="auto", cmap="Blues", vmin=-3, vmax=0)
a.set_xticks(range(6)); a.set_xticklabels(top.columns); a.set_yticks(range(len(top))); a.set_yticklabels(top.index, fontsize=6); a.set_xlabel("Delay $\\tau$")
for i in range(top.shape[0]):
    for j in range(6):
        v = top.values[i, j]
        if not np.isnan(v): a.text(j, i, f"{v:.2f}" if v >= .01 else "<.01", ha="center", va="center", fontsize=4.8, color="white" if v > .08 else "black")
a.set_title("(a) 30 highest scores (bits; shade = log scale)", fontsize=7.5, loc="left")
cb = fig.colorbar(im, ax=a, fraction=.04, pad=.02); cb.set_ticks([-3, -2, -1, 0]); cb.set_ticklabels(["$\\leq 10^{-3}$", "$10^{-2}$", "$10^{-1}$", "$10^{0}$"]); cb.ax.tick_params(labelsize=6)
for i, t in enumerate(W.columns):
    v = np.sort(W[t].dropna().values); b.plot(v, np.linspace(0, 1, len(v)), lw=1.2, label=f"$\\tau$ = {t}", color=[BLUE, ORANGE, GREEN, VERM, "black", GREY][i], ls=["-", "--", "-.", ":", "-", "--"][i])
b.set_xscale("symlog", linthresh=1e-3); b.set_xlim(-1e-3, 1); b.set_xlabel("Score (bits)"); b.set_ylabel("Cumulative share of datasets"); b.legend(frameon=False, fontsize=6.5)
b.set_title("(b) distribution (all eligible datasets)", fontsize=7.5, loc="left")
fig.tight_layout(); fig.savefig("fig/fig_heatmap.png", dpi=300); plt.close(fig)

# ---- synthetic validation panels
ar = pd.read_csv("fig/review_synth_arrangement.csv"); pw = pd.read_csv("fig/review_synth_power.csv"); ln = pd.read_csv("fig/review_synth_length.csv")
fig, ax = plt.subplots(1, 3, figsize=(6.9, 2.6))
for nm, c, m in [("blocks UUUUDDDD vs UDUDUDUD", BLUE, "o"), ("motif first half vs second half", ORANGE, "s")]:
    g = ar[ar.case == nm]; ax[0].plot(range(4), g.score_mean, color=c, marker=m, ms=4, lw=1.2, label="block order" if "blocks" in nm else "motif position")
ax[0].set_xticks(range(4)); ax[0].set_xticklabels([1, 4, 8, 16]); ax[0].set_xlabel("Delay $\\tau$"); ax[0].set_ylabel("Score (bits)"); ax[0].legend(frameon=False, fontsize=6.3)
ax[0].set_title("(a) arrangement / position", fontsize=7.5, loc="left")
for n, c, m in [(20, GREEN, "^"), (50, BLUE, "o"), (100, ORANGE, "s")]:
    g = pw[pw.n_per_class == n]; ax[1].plot(g.delta_phi, g.det_p05, color=c, marker=m, ms=4, lw=1.2, label=f"{n} per class")
ax[1].set_xlabel("$\\phi$ difference (AR(1), base 0.3)"); ax[1].set_ylabel("Detection rate ($p_{label}$ < 0.05)"); ax[1].legend(frameon=False, fontsize=6.3); ax[1].set_title("(b) power", fontsize=7.5, loc="left")
for nm, c, m in [("pure noise", GREY, "o"), ("AR(0.3) vs AR(0.5)", BLUE, "s")]:
    g = ln[ln.case == nm]; ax[2].errorbar(range(len(g)), g.score_mean, yerr=g.score_sd, color=c, marker=m, ms=4, lw=1.2, capsize=2, label=nm)
ax[2].set_xticks(range(5)); ax[2].set_xticklabels([32, 64, 128, 256, 512]); ax[2].set_xlabel("Series length"); ax[2].set_ylabel("Score (bits), mean $\\pm$ SD"); ax[2].legend(frameon=False, fontsize=6.3)
ax[2].set_title("(c) series length", fontsize=7.5, loc="left")
fig.tight_layout(); fig.savefig("fig/fig_synthval.png", dpi=300); plt.close(fig)
print("ok")
