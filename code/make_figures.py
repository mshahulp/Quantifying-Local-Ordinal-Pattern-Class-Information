"""Build manuscript figures from the run CSVs in fig/. Plain, colour-blind-safe (Okabe-Ito), distinguishable in greyscale by marker and line style."""
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.linewidth": 0.7, "xtick.major.width": 0.7, "ytick.major.width": 0.7, "figure.dpi": 150})
BLUE, ORANGE, GREEN, VERM, GREY = "#0072B2", "#E69F00", "#009E73", "#D55E00", "#7f7f7f"
rng = np.random.default_rng(0)

# ---------- data
L = pd.read_csv("fig/long.csv"); L = L[(L.d == 4) & (L.ties == "random") & (L.group == "main")].drop_duplicates(["dataset", "tau"])
W = L.pivot(index="dataset", columns="tau", values="score_mm")
D = pd.read_csv("fig/drops_all2.csv", index_col=0); D.columns = [int(c) if str(c).isdigit() else c for c in D.columns]
A = pd.read_csv("fig/ucr_aug.csv"); S = pd.read_csv("fig/synthetic.csv")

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
fig.tight_layout(); fig.savefig("fig/fig1_synthetic.png", dpi=300); plt.close(fig)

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
fig.tight_layout(); fig.subplots_adjust(bottom=0.3); fig.savefig("fig/fig2_delay.png", dpi=300); plt.close(fig)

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
fig.tight_layout(); fig.savefig("fig/fig3_agreement.png", dpi=300); plt.close(fig)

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
fig.tight_layout(); fig.savefig("fig/fig4_augmented.png", dpi=300); plt.close(fig)
print("ok")
