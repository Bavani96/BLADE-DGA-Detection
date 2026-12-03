"""Aggregate fold results into the tables and figures used in the paper."""
import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # project folder
import os, json, glob, sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon
from sklearn.metrics import roc_curve

R = os.path.join(ROOT, "results")
OUT = os.path.join(ROOT, "paper_assets")
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": "#666666", "axes.labelcolor": "#191919",
                     "xtick.color": "#666666", "ytick.color": "#666666", "grid.color": "#e6e6e6",
                     "savefig.dpi": 300, "savefig.bbox": "tight"})
SER = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
GREY = "#9c9c9c"

rows = [json.loads(l) for f in glob.glob(f"{R}/fold_metrics_seed*.jsonl") for l in open(f)]
df = pd.DataFrame(rows)
MAIN = ["lr", "lgb_lex", "blm", "cnn", "lstm", "proposed", "ens"]
ABL = ["proposed", "abl_mono", "abl_lex_wrd", "abl_lex_blm", "abl_blm_wrd"]
NAME = df.drop_duplicates("model_key").set_index("model_key").model.to_dict()
NAME["proposed"] = "BLADE (ours)"
NAME["ens"] = "BLADE + LR (ours)"

SCHEME = {  # generation scheme, assigned by manual inspection of the corpus
    "suppobox": "Wordlist", "nymaim2": "Wordlist", "ngioweb": "Wordlist", "charbot": "Wordlist",
    "banjori": "Permutation", "fosniw": "Permutation", "dmsniff": "Permutation",
    "monerodownloader": "Hex/hash", "neksminer": "Hex/hash",
    "bumblebee": "Alphanumeric", "chinad": "Alphanumeric", "newgoz": "Alphanumeric", "qadars": "Alphanumeric",
    "reconyc": "Alphanumeric", "shiotob": "Alphanumeric", "murofet": "Alphanumeric", "qsnatch": "Alphanumeric",
    "simda": "Pronounceable", "pushdo": "Pronounceable", "vawtrak": "Pronounceable",
}
scheme = lambda f: SCHEME.get(f, "Random-alpha")


def ms(x, d=3):
    return f"{np.mean(x):.{d}f} ± {np.std(x):.{d}f}"


# ---------------------------------------------------------------- Tables 3/4
def main_table(setting, keys):
    t = []
    sub = df[df.setting == setting]
    for k in keys:
        g = sub[sub.model_key == k]
        if g.empty: continue
        fam = pd.DataFrame([r for r in g["fam_tpr@1"]])  # one row per fold, NaN where family not in fold
        macro = np.nanmean(fam.groupby(g.seed.values).mean().mean(axis=1)) if setting == "lofo" else np.nanmean(fam.mean(axis=0))
        t.append({"Model": NAME[k], "AUC": ms(g.auc), "TPR@1%FPR": ms(g["tpr@1"]),
                  "TPR@0.1%FPR": ms(g["tpr@01"]), "F1@1%": ms(g["f1@1"]),
                  "Macro-family TPR@1%": f"{macro:.3f}", "Test FPR": ms(g["fpr@1"], 4),
                  "OOD FPR (OpenDNS)": ms(g["ood_fpr@1"], 4), "n_folds": len(g)})
    return pd.DataFrame(t)


tabs = {}
for s in ("known", "lofo"):
    tabs[s] = main_table(s, MAIN)
    tabs[s].to_csv(f"{OUT}/table_main_{s}.csv", index=False)
tabs["abl"] = main_table("lofo", ABL)
tabs["abl"].to_csv(f"{OUT}/table_ablation_lofo.csv", index=False)
tabs["abl_known"] = main_table("known", ABL)

# cross-fitting ablation
nocf = [json.loads(l) for f in glob.glob(f"{R}_nocf/fold_metrics_seed*.jsonl") for l in open(f)]
cf_rows = []
if nocf:
    nc = pd.DataFrame(nocf)
    for s in ("known", "lofo"):
        a = df[(df.setting == s) & (df.model_key == "proposed")]
        b = nc[nc.setting == s]
        for lab, g in (("with cross-fitting", a), ("without cross-fitting", b)):
            cf_rows.append({"Setting": s, "Variant": lab, "AUC": ms(g.auc), "TPR@1%FPR": ms(g["tpr@1"]),
                            "TPR@0.1%FPR": ms(g["tpr@01"]), "OOD FPR": ms(g["ood_fpr@1"], 4), "n": len(g)})
pd.DataFrame(cf_rows).to_csv(f"{OUT}/table_crossfit.csv", index=False)

# ---------------------------------------------------------------- per-family (LOFO), averaged over seeds
lofo = df[df.setting == "lofo"]
fam_tab = {}
for k in MAIN + ABL:
    g = lofo[lofo.model_key == k]
    vals = {}
    for r in g["fam_tpr@1"]:
        for f, v in r.items(): vals.setdefault(f, []).append(v)
    fam_tab[k] = {f: np.mean(v) for f, v in vals.items()}
fam_df = pd.DataFrame(fam_tab)
corpus = pd.read_csv(os.path.join(ROOT, "data/corpus.csv"), keep_default_na=False)
counts = corpus[corpus.y == 1].family.value_counts()
fam_df["scheme"] = [scheme(f) for f in fam_df.index]
fam_df["n"] = counts.reindex(fam_df.index).values
fam_df.to_csv(f"{OUT}/table_perfamily_lofo.csv")

known = df[df.setting == "known"]
fam_known = {}
for k in MAIN:
    g = known[known.model_key == k]
    vals = {}
    for r in g["fam_tpr@1"]:
        for f, v in r.items(): vals.setdefault(f, []).append(v)
    fam_known[k] = {f: np.mean(v) for f, v in vals.items()}
fam_known = pd.DataFrame(fam_known)
fam_known.to_csv(f"{OUT}/table_perfamily_known.csv")

# per-scheme macro TPR
sch = fam_df.groupby("scheme")[MAIN].mean()
sch["families"] = fam_df.groupby("scheme").size()
sch.to_csv(f"{OUT}/table_scheme_lofo.csv")

# ---------------------------------------------------------------- Wilcoxon signed-rank tests on per-family TPR (LOFO)
stat = []
for k in MAIN:
    if k in ("proposed",): continue
    a, b = fam_df["proposed"], fam_df[k]
    d = a - b
    w = wilcoxon(a, b, zero_method="wilcox", alternative="two-sided")
    stat.append({"Comparison": f"BLADE vs {NAME[k]}", "mean diff": f"{d.mean():+.3f}",
                 "wins/ties/losses": f"{(d > 1e-9).sum()}/{(abs(d) <= 1e-9).sum()}/{(d < -1e-9).sum()}",
                 "W": w.statistic, "p": w.pvalue})
st = pd.DataFrame(stat)
st["p (Holm)"] = np.minimum(1, np.maximum.accumulate(np.sort(st.p) * (len(st) - np.arange(len(st)))))[np.argsort(np.argsort(st.p))]
st.to_csv(f"{OUT}/table_wilcoxon.csv", index=False)

# efficiency
eff = []
for k in MAIN:
    g = df[df.model_key == k]
    e = {"Model": NAME[k], "Train time (s)": f"{g.fit_s.mean():.1f}", "Inference (µs/domain)": f"{g.infer_us_per_domain.mean():.1f}"}
    if "n_params" in g and g.n_params.notna().any(): e["Params"] = int(g.n_params.dropna().iloc[0])
    eff.append(e)
pd.DataFrame(eff).to_csv(f"{OUT}/table_efficiency.csv", index=False)

# ---------------------------------------------------------------- Figures
COL = {k: c for k, c in zip(["lr", "lgb_lex", "blm", "cnn", "lstm", "proposed", "ens"], SER)}

# Fig 2: known vs unseen gap
fig, ax = plt.subplots(figsize=(6.6, 2.8))
x = np.arange(len(MAIN)); w = 0.38
kv = [known[known.model_key == k]["tpr@1"].mean() for k in MAIN]
lv = [lofo[lofo.model_key == k]["tpr@1"].mean() for k in MAIN]
le = [lofo[lofo.model_key == k]["tpr@1"].std() for k in MAIN]
b1 = ax.bar(x - w / 2 - 0.01, kv, w, color="#84b9f3", label="Known families (stratified CV)")
b2 = ax.bar(x + w / 2 + 0.01, lv, w, color="#1b64be", yerr=le, error_kw=dict(ecolor="#666666", lw=0.8, capsize=2),
            label="Unseen families (leave-family-group-out)")
for i in range(len(MAIN)):
    ax.text(x[i] - w / 2, kv[i] + 0.015, f"{kv[i]:.2f}", ha="center", fontsize=7, color="#191919")
    ax.text(x[i] + w / 2, lv[i] + le[i] + 0.015, f"{lv[i]:.2f}", ha="center", fontsize=7, color="#191919")
WRAP = {"lr": "LR-\nCharNgram", "lgb_lex": "GBM-\nLexical", "blm": "BLM-\nOneClass", "cnn": "CharCNN", "lstm": "LSTM",
        "proposed": "BLADE\n(ours)", "ens": "BLADE + LR\n(ours)"}
ax.set_xticks(x); ax.set_xticklabels([WRAP[k] for k in MAIN], fontsize=7.5)
ax.set_ylabel("TPR at 1% FPR"); ax.set_ylim(0, 1.05); ax.yaxis.grid(True); ax.set_axisbelow(True)
ax.legend(frameon=False, fontsize=7.5, loc="upper left", ncol=2)
fig.savefig(f"{OUT}/fig2_known_vs_unseen.png"); plt.close(fig)

# Fig 3: per-family heatmap (LOFO)
order = fam_df.sort_values(["scheme", "proposed"]).index
hm = fam_df.loc[order, MAIN].values
fig, ax = plt.subplots(figsize=(5.2, 8.2))
from matplotlib.colors import LinearSegmentedColormap
cmap = LinearSegmentedColormap.from_list("blue", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
im = ax.imshow(hm, aspect="auto", cmap=cmap, vmin=0, vmax=1)
for i in range(hm.shape[0]):
    for j in range(hm.shape[1]):
        ax.text(j, i, f"{hm[i, j]:.2f}", ha="center", va="center", fontsize=6,
                color="#ffffff" if hm[i, j] > 0.6 else "#191919")
ax.set_xticks(range(len(MAIN))); ax.set_xticklabels([NAME[k] for k in MAIN], rotation=35, ha="right", fontsize=7.5)
ax.set_yticks(range(len(order))); ax.set_yticklabels([f"{f} [{scheme(f)}]" for f in order], fontsize=7)
ax.spines[:].set_visible(False); ax.tick_params(length=0)
prev = None
for i, f in enumerate(order):
    if prev is not None and scheme(f) != prev: ax.axhline(i - 0.5, color="#191919", lw=0.8)
    prev = scheme(f)
cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02); cb.set_label("TPR at 1% FPR (unseen family)"); cb.outline.set_visible(False)
fig.savefig(f"{OUT}/fig3_perfamily_heatmap.png"); plt.close(fig)

# Fig 4: pooled ROC (LOFO, seed 0), log-scale FPR
fig, axs = plt.subplots(1, 2, figsize=(6.8, 2.9), sharey=True)
for ax, s in zip(axs, ("known", "lofo")):
    for k in MAIN:
        fs = sorted(glob.glob(f"{R}/scores_{s}_s*_f*_{k}.npz"))
        if not fs: continue
        grid = np.logspace(-4, 0, 400)
        curves = []
        for f in fs:  # vertical averaging of per-fold ROC curves
            z = np.load(f); a, b, _ = roc_curve(z["yt"], z["st"])
            curves.append(np.interp(grid, a, b))
        fpr, tpr = grid, np.mean(curves, axis=0)
        ax.plot(fpr, tpr, lw=2 if k in ("proposed", "ens") else 1.2, color=COL[k], label=NAME[k])
    ax.set_xscale("log"); ax.set_xlim(1e-4, 1); ax.set_ylim(0, 1); ax.grid(True, which="major")
    ax.axvline(0.01, color=GREY, lw=0.8, ls="--")
    ax.set_xlabel("False positive rate (log)"); ax.set_title("Known families" if s == "known" else "Unseen families", fontsize=9)
axs[0].set_ylabel("True positive rate")
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, frameon=False, fontsize=7.5, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.17))
fig.savefig(f"{OUT}/fig4_roc.png"); plt.close(fig)

# Fig 5: ablation
fig, ax = plt.subplots(figsize=(5.4, 2.4))
labs = [NAME[k] for k in ABL]
v = [lofo[lofo.model_key == k]["tpr@1"].mean() for k in ABL]
e = [lofo[lofo.model_key == k]["tpr@1"].std() for k in ABL]
vk = [known[known.model_key == k]["tpr@1"].mean() for k in ABL]
y = np.arange(len(ABL))
ax.barh(y + 0.2, vk, 0.36, color="#84b9f3", label="Known families")
ax.barh(y - 0.2, v, 0.36, color="#1b64be", xerr=e, error_kw=dict(ecolor="#666666", lw=0.8, capsize=2), label="Unseen families")
for i in range(len(ABL)):
    ax.text(v[i] + e[i] + 0.01, y[i] - 0.2, f"{v[i]:.3f}", va="center", fontsize=7)
    ax.text(vk[i] + 0.01, y[i] + 0.2, f"{vk[i]:.3f}", va="center", fontsize=7)
ax.set_yticks(y); ax.set_yticklabels(labs, fontsize=7.5); ax.invert_yaxis()
ax.set_xlabel("TPR at 1% FPR"); ax.set_xlim(0, 1.0); ax.xaxis.grid(True); ax.set_axisbelow(True)
ax.legend(frameon=False, fontsize=7, loc="lower right")
fig.savefig(f"{OUT}/fig5_ablation.png"); plt.close(fig)

# print everything for the write-up
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 20)
for k, t in tabs.items():
    print(f"\n== {k}\n", t.to_string(index=False))
print("\n== crossfit\n", pd.DataFrame(cf_rows).to_string(index=False))
print("\n== scheme\n", sch.round(3).to_string())
print("\n== wilcoxon\n", st.to_string(index=False))
print("\n== efficiency\n", pd.DataFrame(eff).to_string(index=False))
print("\n== per-family lofo\n", fam_df.loc[order, MAIN + ["n"]].round(3).to_string())
