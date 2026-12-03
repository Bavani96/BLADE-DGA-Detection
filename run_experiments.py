"""Main experiment driver.

Settings
  known : stratified 5-fold CV over all domains (every family seen in training)
  lofo  : leave-family-group-out 5-fold CV; DGA families are partitioned into 5 groups
          and each group is withheld entirely from training (unseen-family setting).
Operating point: threshold set on held-out *benign validation* labels so that
validation FPR = 1% (and 0.1%); applied unchanged to test and to the OOD benign set.
"""
import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # project folder
import os, sys, json, time, argparse
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import roc_auc_score, f1_score, precision_score
sys.path.insert(0, os.path.dirname(__file__))
import features as F
import models as M

ap = argparse.ArgumentParser()
ap.add_argument("--settings", default="known,lofo")
ap.add_argument("--models", default="lr,lgb_lex,blm,proposed,abl_mono,abl_lex_blm,abl_lex_wrd,abl_blm_wrd,ens,cnn,lstm")
ap.add_argument("--seed", type=int, default=0, help="family-to-fold assignment seed")
ap.add_argument("--out", default=os.path.join(ROOT, "results"))
ap.add_argument("--save_scores", type=int, default=1)
ap.add_argument("--crossfit", type=int, default=1)
ap.add_argument("--famval", type=int, default=0, help="lofo: early-stopping validation uses held-out training families")
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)

D = os.path.join(ROOT, "data")
df = pd.read_csv(os.path.join(D, "corpus.csv"), keep_default_na=False)
ood = pd.read_csv(os.path.join(D, "benign_ood_opendns.csv"), keep_default_na=False)
all_labels = sorted(set(df.label) | set(ood.label))

# static features (do not depend on training data)
cache_p = os.path.join(D, "static_feats.npz")
if os.path.exists(cache_p):
    z = np.load(cache_p, allow_pickle=True)
    STATIC = dict(zip(z["labels"], z["X"]))
else:
    t = time.time()
    X = np.hstack([F.build_matrix(all_labels, groups=("lex",)), F.build_matrix(all_labels, groups=("wrd",))])
    np.savez(cache_p, labels=np.array(all_labels, dtype=object), X=X)
    STATIC = dict(zip(all_labels, X))
    print(f"static features {X.shape} in {time.time()-t:.1f}s", flush=True)
NLEX = len(F.LEX_NAMES)


def make_featfn(blm_rows):
    def featfn(labels, groups):
        cols = []
        S = np.stack([STATIC[l] for l in labels])
        if "lex" in groups: cols.append(S[:, :NLEX])
        if "blm" in groups: cols.append(np.stack([blm_rows[l] for l in labels]))
        if "wrd" in groups: cols.append(S[:, NLEX:])
        return np.hstack(cols)
    return featfn


def get_model(key):
    return {
        "lr": lambda: M.LRNgram(),
        "lgb_lex": lambda: M.GBMFeatures(("lex",), "GBM-Lexical"),
        "blm": lambda: M.BLMOnly(),
        "proposed": lambda: M.GBMFeatures(("lex", "blm", "wrd"), "BLADE (proposed)"),
        "abl_mono": lambda: M.GBMFeatures(("lex", "blm", "wrd"), "BLADE + monotone", monotone=True),
        "abl_lex_blm": lambda: M.GBMFeatures(("lex", "blm"), "BLADE w/o WRD"),
        "abl_lex_wrd": lambda: M.GBMFeatures(("lex", "wrd"), "BLADE w/o BLM"),
        "abl_blm_wrd": lambda: M.GBMFeatures(("blm", "wrd"), "BLADE w/o LEX"),
        "ens": lambda: M.Ensemble([M.LRNgram(), M.GBMFeatures(("lex", "blm", "wrd"), "BLADE")], "BLADE+LR ensemble"),
        "cnn": lambda: M.TorchModel("cnn"),
        "lstm": lambda: M.TorchModel("lstm"),
    }[key]()


def family_groups(seed, k=5):
    fams = sorted(f for f in df.family.unique() if f != "benign")
    sizes = df[df.y == 1].family.value_counts().to_dict()
    rng = np.random.RandomState(seed)
    order = list(rng.permutation(fams))
    order.sort(key=lambda f: -sizes[f])  # stable sort keeps random order within ties
    # greedy size balancing, with random tie-breaking via permutation above
    bins = [[] for _ in range(k)]
    load = [0] * k
    for f in order:
        i = int(np.argmin(load)); bins[i].append(f); load[i] += sizes[f]
    return bins


def folds(setting, seed):
    k = 5
    if setting == "known":
        skf = StratifiedKFold(k, shuffle=True, random_state=seed)
        for i, (tr, te) in enumerate(skf.split(df, df.family)):
            yield i, tr, te, None
    else:
        bins = family_groups(seed, k)
        ben_idx = np.where(df.y == 0)[0]
        rng = np.random.RandomState(100 + seed)
        ben_fold = rng.randint(0, k, len(ben_idx))
        for i in range(k):
            te_b = ben_idx[ben_fold == i]
            tr_b = ben_idx[ben_fold != i]
            te_d = np.where(df.family.isin(bins[i]))[0]
            tr_d = np.where((df.y == 1) & ~df.family.isin(bins[i]))[0]
            yield i, np.concatenate([tr_b, tr_d]), np.concatenate([te_b, te_d]), bins[i]


def thr_at_fpr(scores_benign, fpr):
    return float(np.quantile(scores_benign, 1 - fpr))


def main():
    res_path = os.path.join(args.out, f"fold_metrics_seed{args.seed}.jsonl")
    done = set()
    if os.path.exists(res_path):
        for line in open(res_path):
            r = json.loads(line); done.add((r["setting"], r["fold"], r["model_key"]))

    for setting in args.settings.split(","):
        for fold, tr, te, held in folds(setting, args.seed):
            todo = [m for m in args.models.split(",") if (setting, fold, m) not in done]
            if not todo:
                continue
            dtr, dte = df.iloc[tr], df.iloc[te]
            # validation split from training (stratified by family) for early stopping + threshold
            if setting == "lofo" and args.famval:
                # family-disjoint validation: ~10% of training DGA families + 10% benign
                rng = np.random.RandomState(1000 + fold)
                trf = sorted(f for f in dtr.family.unique() if f != "benign")
                sizes = dtr[dtr.y == 1].family.value_counts()
                vf, acc = [], 0
                for f in rng.permutation(trf):
                    if acc >= 0.1 * sizes.sum(): break
                    vf.append(f); acc += sizes[f]
                bmask = (dtr.y == 0).values & (rng.rand(len(dtr)) < 0.1)
                vmask = bmask | dtr.family.isin(vf).values
                dfit, dval = dtr[~vmask], dtr[vmask]
            else:
                dfit, dval = train_test_split(dtr, test_size=0.1, random_state=fold, stratify=dtr.family)
            t0 = time.time()
            # Benign LM. Cross-fitting: each benign *training* label is scored by an LM that
            # never saw it (5-way out-of-fold); everything else is scored by the full LM.
            ben_fit = np.array(sorted(set(dfit[dfit.y == 0].label)), dtype=object)
            lm = F.CharNgramLM(order=4).fit(ben_fit)
            need = set(dfit.label) | set(dval.label) | set(dte.label) | set(ood.label)
            blm_rows = {l: np.array(F.blm_features(lm, l), dtype=np.float32) for l in need}
            if args.crossfit:
                cf = np.random.RandomState(fold).randint(0, 5, len(ben_fit))
                for k in range(5):
                    lm_k = F.CharNgramLM(order=4).fit(ben_fit[cf != k])
                    for l in ben_fit[cf == k]:
                        blm_rows[l] = np.array(F.blm_features(lm_k, l), dtype=np.float32)
            featfn = make_featfn(blm_rows)
            print(f"[{setting} f{fold}] held={held} BLM ready {time.time()-t0:.1f}s", flush=True)
            Xf, yf = list(dfit.label), dfit.y.values
            Xv, yv = list(dval.label), dval.y.values
            Xt, yt = list(dte.label), dte.y.values
            for mk in todo:
                m = get_model(mk)
                t1 = time.time()
                m.fit(Xf, yf, Xv, yv, featfn=featfn, lm=lm)
                fit_s = time.time() - t1
                sv = m.score(Xv)
                t2 = time.time(); st = m.score(Xt); inf_s = time.time() - t2
                so = m.score(list(ood.label))
                vb = sv[yv == 0]
                r = {"setting": setting, "fold": fold, "seed": args.seed, "model_key": mk, "model": m.name,
                     "held_families": held, "fit_s": fit_s, "infer_us_per_domain": 1e6 * inf_s / len(Xt),
                     "auc": float(roc_auc_score(yt, st))}
                for tag, fpr in (("1", 0.01), ("01", 0.001)):
                    th = thr_at_fpr(vb, fpr)
                    pred = (st >= th).astype(int)
                    r[f"tpr@{tag}"] = float(pred[yt == 1].mean())
                    r[f"fpr@{tag}"] = float(pred[yt == 0].mean())
                    r[f"f1@{tag}"] = float(f1_score(yt, pred))
                    r[f"prec@{tag}"] = float(precision_score(yt, pred, zero_division=0))
                    r[f"ood_fpr@{tag}"] = float((so >= th).mean())
                    r[f"fam_tpr@{tag}"] = {f: float(pred[(dte.family.values == f)].mean()) for f in dte.family.unique() if f != "benign"}
                if hasattr(m, "n_params"): r["n_params"] = m.n_params()
                if hasattr(m, "epochs_run"): r["epochs"] = m.epochs_run
                with open(res_path, "a") as fh:
                    fh.write(json.dumps(r) + "\n")
                if args.save_scores:
                    np.savez_compressed(os.path.join(args.out, f"scores_{setting}_s{args.seed}_f{fold}_{mk}.npz"),
                                        yt=yt, st=st.astype(np.float32), fam=dte.family.values.astype(str), so=so.astype(np.float32),
                                        th1=thr_at_fpr(vb, 0.01), th01=thr_at_fpr(vb, 0.001))
                print(f"  {m.name:22s} AUC={r['auc']:.4f} TPR@1%={r['tpr@1']:.4f} FPR={r['fpr@1']:.4f} "
                      f"OOD-FPR={r['ood_fpr@1']:.4f} fit={fit_s:.0f}s", flush=True)


if __name__ == "__main__":
    main()
