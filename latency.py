"""End-to-end latency: raw label string -> score, including all feature extraction.
Batch of 5,000 unseen labels, 2 threads, median of 3 runs."""
import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # project folder
import os, sys, time, json
import numpy as np, pandas as pd
sys.argv = [sys.argv[0], "--out", "/tmp/_unused"]
sys.path.insert(0, os.path.dirname(__file__))
import run_experiments as RE
import features as F, models as M
from sklearn.model_selection import train_test_split

df = RE.df
dtr, dte = train_test_split(df, test_size=5000, random_state=1, stratify=df.y)
dfit, dval = train_test_split(dtr, test_size=0.1, random_state=0, stratify=dtr.y)
X = list(dte.label)
ben = list(dfit[dfit.y == 0].label)
lm = F.CharNgramLM(4).fit(ben)
rows = {l: np.array(F.blm_features(lm, l), dtype=np.float32) for l in set(dfit.label) | set(dval.label)}


def end2end_featfn(labels, groups):
    return F.build_matrix(labels, lm=lm, groups=groups)


out = {}
models = {"lr": M.LRNgram(), "proposed": M.GBMFeatures(("lex", "blm", "wrd"), "BLADE"),
          "lgb_lex": M.GBMFeatures(("lex",), "GBM-Lexical"), "blm": M.BLMOnly(),
          "cnn": M.TorchModel("cnn"), "lstm": M.TorchModel("lstm")}
for k, m in models.items():
    m.fit(list(dfit.label), dfit.y.values, list(dval.label), dval.y.values, featfn=RE.make_featfn(rows), lm=lm)
    if isinstance(m, M.GBMFeatures):
        m.featfn = end2end_featfn  # score from raw strings
    ts = []
    for _ in range(3):
        t = time.perf_counter(); m.score(X); ts.append(time.perf_counter() - t)
    out[k] = 1e6 * np.median(ts) / len(X)
    print(k, f"{out[k]:.1f} us/domain", flush=True)
json.dump(out, open(os.path.join(ROOT, "paper_assets/latency_end2end.json"), "w"), indent=1)
