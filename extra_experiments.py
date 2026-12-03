"""Supplementary experiments:
 (1) learning curve: unseen-family TPR vs. number of DGA families available for training
 (2) BLADE feature importance (gain) on the full corpus
"""
import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # project folder
import os, sys, json, time
import numpy as np, pandas as pd
sys.argv = [sys.argv[0], "--settings", "lofo", "--models", "proposed", "--out", "/tmp/_unused"]
sys.path.insert(0, os.path.dirname(__file__))
import run_experiments as RE  # reuses data, static features, fold logic (nothing pending -> loop exits fast)
import features as F, models as M
from sklearn.model_selection import train_test_split

OUT = os.path.join(ROOT, "paper_assets")
df, ood = RE.df, RE.ood


def blm_for(dfit, need, seed):
    ben = np.array(sorted(set(dfit[dfit.y == 0].label)), dtype=object)
    lm = F.CharNgramLM(4).fit(ben)
    rows = {l: np.array(F.blm_features(lm, l), dtype=np.float32) for l in need}
    cf = np.random.RandomState(seed).randint(0, 5, len(ben))
    for k in range(5):
        lk = F.CharNgramLM(4).fit(ben[cf != k])
        for l in ben[cf == k]:
            rows[l] = np.array(F.blm_features(lk, l), dtype=np.float32)
    return lm, rows


# ---------------- (1) learning curve
lc = []
for fold, tr, te, held in RE.folds("lofo", 0):
    dtr, dte = df.iloc[tr], df.iloc[te]
    fams = sorted(f for f in dtr.family.unique() if f != "benign")
    dfit0, dval0 = train_test_split(dtr, test_size=0.1, random_state=fold, stratify=dtr.family)
    lm, rows = blm_for(dfit0, set(df.label), fold)
    featfn = RE.make_featfn(rows)
    for m in (2, 4, 8, 16, len(fams)):
        for draw in range(3 if m < len(fams) else 1):
            rng = np.random.RandomState(10 * fold + draw)
            keep = set(rng.choice(fams, m, replace=False)) | {"benign"}
            dfit, dval = dfit0[dfit0.family.isin(keep)], dval0[dval0.family.isin(keep)]
            for mk, mdl in (("lr", M.LRNgram()), ("lgb_lex", M.GBMFeatures(("lex",), "GBM-Lexical")),
                            ("proposed", M.GBMFeatures(("lex", "blm", "wrd"), "BLADE"))):
                mdl.fit(list(dfit.label), dfit.y.values, list(dval.label), dval.y.values, featfn=featfn, lm=lm)
                sv = mdl.score(list(dval.label)); th = np.quantile(sv[dval.y.values == 0], 0.99)
                st = mdl.score(list(dte.label))
                lc.append({"fold": fold, "m": m, "draw": draw, "model": mk,
                           "tpr@1": float((st[dte.y.values == 1] >= th).mean()),
                           "fpr@1": float((st[dte.y.values == 0] >= th).mean())})
    print("fold", fold, "done", flush=True)
lc = pd.DataFrame(lc)
lc.to_csv(f"{OUT}/learning_curve_raw.csv", index=False)
print(lc.groupby(["model", "m"])["tpr@1"].agg(["mean", "std"]).round(3))

# ---------------- (2) importance on full corpus
dfit, dval = train_test_split(df, test_size=0.1, random_state=0, stratify=df.family)
lm, rows = blm_for(dfit, set(df.label), 0)
g = M.GBMFeatures(("lex", "blm", "wrd"), "BLADE").fit(list(dfit.label), dfit.y.values, list(dval.label), dval.y.values, featfn=RE.make_featfn(rows))
imp = pd.Series(g.clf.booster_.feature_importance("gain"), index=F.names()).sort_values(ascending=False)
imp = imp / imp.sum()
imp.to_csv(f"{OUT}/feature_importance.csv")
print(imp.round(4))
grp = {"LEX": imp[F.LEX_NAMES].sum(), "BLM": imp[F.BLM_NAMES].sum(), "WRD": imp[F.WRD_NAMES].sum()}
print(grp)
json.dump({k: float(v) for k, v in grp.items()}, open(f"{OUT}/feature_importance_groups.json", "w"))
