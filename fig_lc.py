import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # project folder
import pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#666666", "xtick.color": "#666666", "ytick.color": "#666666", "grid.color": "#e6e6e6"})
A = os.path.join(ROOT, "paper_assets")
d = pd.read_csv(f"{A}/learning_curve_raw.csv")
mx = d.groupby("fold").m.transform("max"); d["x"] = np.where(d.m < mx, d.m, 28.6)
g = d.groupby(["model", "x", "fold"])["tpr@1"].mean().groupby(["model", "x"]).agg(["mean", "std"]).reset_index()
fig, ax = plt.subplots(figsize=(5.2, 2.8))
for k, lab, c, lw in (("proposed", "BLADE (ours)", "#008a17", 2.2), ("lr", "LR-CharNgram", "#257de0", 1.5), ("lgb_lex", "GBM-Lexical", "#f47230", 1.5)):
    s = g[g.model == k]
    ax.plot(s.x, s["mean"], marker="o", ms=4, lw=lw, color=c)
    ax.text(s.x.iloc[-1] * 1.07, s["mean"].iloc[-1], lab, va="center", fontsize=8, color="#191919")
ax.set_xscale("log", base=2); ax.set_xticks([2, 4, 8, 16, 28.6]); ax.set_xticklabels(["2", "4", "8", "16", "all\n(28-29)"])
ax.set_xlim(1.7, 60); ax.set_ylim(0, 0.8); ax.yaxis.grid(True); ax.set_axisbelow(True)
ax.set_xlabel("DGA families available for training"); ax.set_ylabel("TPR at 1% FPR\n(unseen families)")
fig.savefig(f"{A}/fig5_learning_curve.png", dpi=300, bbox_inches="tight")
print(g.round(3))
