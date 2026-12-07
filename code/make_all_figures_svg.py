"""Make all manuscript figures as SVG.

Usage (from the folder that contains results/):
    pip install numpy pandas matplotlib scipy
    python make_all_figures_svg.py                      # reads results/, writes figures/
    python make_all_figures_svg.py --data results --out figures

Output files (manuscript figure number in brackets):
    fig_method.svg [1], fig1_synthetic.svg [2], fig_synthval.svg [3], fig2_delay.svg [4],
    fig_heatmap.svg [5], fig4_augmented.svg [6], fig3_agreement.svg [7]
Text stays editable in SVG editors (Inkscape, Illustrator) because fonts are not converted to paths.
"""
import argparse, os, sys
_ap = argparse.ArgumentParser()
_ap.add_argument("--data", default="results"); _ap.add_argument("--out", default="figures")
_a = _ap.parse_args(); DATA, OUT = _a.data.rstrip("/"), _a.out.rstrip("/")
os.makedirs(OUT, exist_ok=True)

# ===== part 1 =====
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

plt.rcParams.update({"svg.fonttype": "none", "font.family": "DejaVu Sans", "font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.linewidth": 0.7, "xtick.major.width": 0.7, "ytick.major.width": 0.7, "figure.dpi": 150})
BLUE, ORANGE, GREEN, VERM, GREY = "#0072B2", "#E69F00", "#009E73", "#D55E00", "#7f7f7f"
rng = np.random.default_rng(0)

# ---------- data
L = pd.read_csv(DATA + "/long.csv"); L = L[(L.d == 4) & (L.ties == "random") & (L.group == "main")].drop_duplicates(["dataset", "tau"])
W = L.pivot(index="dataset", columns="tau", values="score_mm")
D = pd.read_csv(DATA + "/drops_all2.csv", index_col=0); D.columns = [int(c) if str(c).isdigit() else c for c in D.columns]
A = pd.read_csv(DATA + "/ucr_aug.csv"); S = pd.read_csv(DATA + "/synthetic.csv")

# ---------- Figure 1: synthetic
fig, ax = plt.subplots(figsize=(6.3, 3.3))
s = S[S.d == 4].set_index("dataset"); order = ["sawtooth", "ar_pos_neg", "sine_freq", "trend_easy", "trend_hard", "level_only", "variance_only", "level_discrete", "pure_noise"]
y = np.arange(len(order))[::-1]
ax.axhspan(y[4] - .5, y[0] + .5 + 0, color="#f2f2f2", zorder=0) if False else None
ax.scatter(s.loc[order, "score_mm"], y, marker="o", s=34, color=BLUE, label="Order information (score)", zorder=3)
ax.scatter(s.loc[order, "I_value_mm"], y, marker="s", s=30, facecolor="white", edgecolor=ORANGE, linewidth=1.3, label="Value-only information", zorder=3)
ax.set_yticks(y); ax.set_yticklabels(["sawtooth", "AR(1) +0.8 / -0.8", "sine, two frequencies", "trend, low noise", "trend, high noise (hard case)",
                                      "level shift", "variance", "level shift, rounded (ties)", "pure noise"])
ax.axhline(y[4] - .5, color=GREY, lw=.6, ls=":")  # dotted line: order-dependent sets above, order-free below
ax.set_xlabel("Information about the class (bits, d = 4, $\\tau$ = 1)"); ax.set_xlim(-0.01, 0.29); ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.45, -0.2), ncol=2, fontsize=7)
fig.tight_layout(); fig.savefig(OUT + "/fig1_synthetic.svg"); plt.close(fig)

# ---------- Figure 2: score vs delay
fig, (a, b) = plt.subplots(1, 2, figsize=(6.5, 3.4), gridspec_kw={"width_ratios": [1.1, 1]})
taus = [1, 4, 8, 16]; thr = 1e-3
for i, t in enumerate(taus):
    v = W[t].dropna().values; x = np.full(len(v), i) + rng.uniform(-.28, .28, len(v))
    a.scatter(x, np.maximum(v, thr / 2), s=5, color=GREY, alpha=.55, linewidths=0)
    q = np.percentile(v, [25, 50, 75]); a.plot([i - .33, i + .33], [q[1]] * 2, color=BLUE, lw=2); a.plot([i, i], [q[0], q[2]], color=BLUE, lw=1)
a.set_yscale("log"); a.set_ylim(thr / 3, 1.5); a.set_xticks(range(4)); a.set_xticklabels(taus); a.set_xlabel("Delay $\\tau$"); a.set_ylabel("Score (bits), d = 4")
a.set_yticks([thr / 2, 1e-2, 1e-1, 1]); a.set_yticklabels(["$\\leq 10^{-3}$", "$10^{-2}$", "$10^{-1}$", "$10^{0}$"]); a.minorticks_off(); a.set_title("(a) all datasets; line = median, bar = IQR", fontsize=7.5, loc="left")
ex = {"CBF": (GREEN, "o", "-"), "TwoPatterns": (ORANGE, "s", "--"), "FordA": (VERM, "^", "-."), "SemgHandMovementCh2": (BLUE, "D", ":"), "SwedishLeaf": ("black", "v", "-")}
for k, (c, m, ls) in ex.items():
    v = W.loc[k, taus].values; b.plot(range(4), np.maximum(v, thr / 2), color=c, marker=m, ms=4, lw=1.2, ls=ls, label=k)
b.set_yscale("log"); b.set_ylim(thr / 3, 1.5); b.set_xticks(range(4)); b.set_xticklabels(taus); b.set_xlabel("Delay $\\tau$"); b.legend(frameon=False, fontsize=6.3, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2)
b.set_title("(b) selected datasets", fontsize=7.5, loc="left"); b.tick_params(labelleft=False)
fig.tight_layout(); fig.subplots_adjust(bottom=0.3); fig.savefig(OUT + "/fig2_delay.svg"); plt.close(fig)

# ---------- Figure 3: score vs accuracy drops
d8 = D.dropna(subset=[8])
def boot(x, y, n=2000):
    r = []
    for _ in range(n):
        i = rng.integers(0, len(x), len(x)); r.append(spearmanr(x[i], y[i])[0])
    return np.percentile(r, [2.5, 97.5])
fig, ax = plt.subplots(1, 3, figsize=(6.8, 2.6), gridspec_kw={"width_ratios": [1, 1, 1.05]})
for k, (col, ttl, c, m) in enumerate([("fix", "(a) Fixed permutation", ORANGE, "s"), ("ind", "(b) Independent shuffle", BLUE, "o")]):
    x = d8[8].values; yv = d8[col].values
    ax[k].scatter(np.maximum(x, 3e-4), yv, s=9, color=c, marker=m, alpha=.8, linewidths=0)
    ax[k].set_xscale("log"); ax[k].set_xlim(2.5e-4, 1.5); ax[k].set_ylim(-0.1, 0.95)
    ax[k].set_xlabel("Score (bits), d = 4, $\\tau$ = 8"); ax[k].set_title(ttl, fontsize=7.5, loc="left")
    ax[k].text(0.03, 0.97, f"Spearman {spearmanr(x, yv)[0]:+.2f}\nn = {len(x)}", transform=ax[k].transAxes, ha="left", va="top", fontsize=6.8)
ax[0].set_ylabel("Accuracy drop"); ax[1].tick_params(labelleft=False)
for col, c, m, lab, off in [("fix", ORANGE, "s", "fixed permutation", -.12), ("ind", BLUE, "o", "independent shuffle", 0), ("srt", GREEN, "^", "sorted values", .12)]:
    rr, lo, hi = [], [], []
    for t in [1, 4, 8, 16]:
        g = D.dropna(subset=[t]); r = spearmanr(g[t], g[col])[0]; l, h = boot(g[t].values, g[col].values); rr.append(r); lo.append(r - l); hi.append(h - r)
    ax[2].errorbar(np.arange(4) + off, rr, yerr=[lo, hi], color=c, marker=m, ms=4, lw=1, capsize=2, label=lab)
ax[2].axhline(0, color=GREY, lw=.6); ax[2].set_xticks(range(4)); ax[2].set_xticklabels([1, 4, 8, 16]); ax[2].set_xlabel("Delay $\\tau$"); ax[2].set_ylabel("Spearman, score vs drop")
ax[2].set_title("(c) Agreement by delay", fontsize=7.5, loc="left"); ax[2].set_ylim(-0.3, 0.7); ax[2].legend(frameon=False, fontsize=6.2, loc="lower right")
fig.tight_layout(); fig.savefig(OUT + "/fig3_agreement.svg"); plt.close(fig)

# ---------- Figure 4: Augmented
fig, ax = plt.subplots(1, 2, figsize=(6.3, 2.9))
for k, (t, mk, c) in enumerate([(1, "o", BLUE), (8, "s", ORANGE)]):
    g = A[A.tau == t][["dataset", "score_mm"]].merge(L[L.tau == t][["dataset", "score_mm"]], on="dataset", suffixes=("_aug", "_ori"))
    x, yv = np.maximum(g.score_mm_ori, 3e-4), np.maximum(g.score_mm_aug, 3e-4)
    ax[k].scatter(x, yv, s=9, marker=mk, color=c, alpha=.8, linewidths=0); lim = [2.5e-4, 1.5]
    ax[k].plot(lim, lim, color=GREY, lw=.8, ls="--", label="equal"); ax[k].plot(lim, [l * 0.83 for l in lim], color="black", lw=.8, ls=":", label="0.83 x (dilution bound)")
    ax[k].set_xscale("log"); ax[k].set_yscale("log"); ax[k].set_xlim(lim); ax[k].set_ylim(lim)
    ax[k].set_xlabel("Original score (bits)"); ax[k].set_title(f"$\\tau$ = {t}; Spearman {spearmanr(g.score_mm_ori, g.score_mm_aug)[0]:.2f}", fontsize=7.5, loc="left")
ax[0].set_ylabel("UCR Augmented score (bits)"); ax[0].legend(frameon=False, fontsize=6.3, loc="upper left")
fig.tight_layout(); fig.savefig(OUT + "/fig4_augmented.svg"); plt.close(fig)
print("ok")


# ===== part 2 =====
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
plt.rcParams.update({"svg.fonttype": "none", "font.family": "DejaVu Sans", "font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150})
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
fig.savefig(OUT + "/fig_method.svg", bbox_inches="tight"); plt.close(fig)

# ---- heatmap + distribution
L = pd.read_csv(DATA + "/long.csv"); L = L[(L.d == 4) & (L.ties == "random") & (L.group == "main")].drop_duplicates(["dataset", "tau"])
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
fig.tight_layout(); fig.savefig(OUT + "/fig_heatmap.svg"); plt.close(fig)

# ---- synthetic validation panels
ar = pd.read_csv(DATA + "/review_synth_arrangement.csv"); pw = pd.read_csv(DATA + "/review_synth_power.csv"); ln = pd.read_csv(DATA + "/review_synth_length.csv")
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
fig.tight_layout(); fig.savefig(OUT + "/fig_synthval.svg"); plt.close(fig)
print("ok")
