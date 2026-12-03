"""Detectors compared in the study. Every model exposes fit(train_labels, y, val_labels, yv)
and score(labels) -> higher = more likely DGA."""
import time
import numpy as np
import torch, torch.nn as nn
import lightgbm as lgb
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
import features as F

torch.set_num_threads(2)
CHARS = "abcdefghijklmnopqrstuvwxyz0123456789-"
C2I = {c: i + 1 for i, c in enumerate(CHARS)}
MAXLEN = 64


def encode(labels):
    X = np.zeros((len(labels), MAXLEN), dtype=np.int64)
    for i, s in enumerate(labels):
        s = s[-MAXLEN:]
        X[i, MAXLEN - len(s):] = [C2I.get(c, 0) for c in s]  # left-pad
    return torch.from_numpy(X)


class LRNgram:
    name = "LR-CharNgram"

    def fit(self, X, y, Xv=None, yv=None, **kw):
        self.vec = TfidfVectorizer(analyzer="char", ngram_range=(1, 4), min_df=2, sublinear_tf=True)
        self.clf = LogisticRegression(C=4.0, max_iter=2000, solver="liblinear")
        self.clf.fit(self.vec.fit_transform(X), y)
        return self

    def score(self, X):
        return self.clf.predict_proba(self.vec.transform(X))[:, 1]


class GBMFeatures:
    """LightGBM over a chosen set of feature groups. Feature matrices are passed in
    pre-computed (dict label->row) for speed."""

    def __init__(self, groups, name, monotone=False, num_leaves=63):
        self.groups, self.name, self.monotone, self.num_leaves = groups, name, monotone, num_leaves

    def fit(self, X, y, Xv=None, yv=None, featfn=None, **kw):
        self.featfn = featfn
        mono = None
        if self.monotone:
            # +1: larger value => more DGA-like; -1: larger => more benign-like
            sign = {n: 1 for n in F.BLM_NAMES}
            sign.update({"wrd_coverage": -1, "wrd_mean_zipf": -1, "wrd_min_zipf": -1, "wrd_longest": -1})
            mono = [sign.get(n, 0) for n in F.names(self.groups)]
        self.clf = lgb.LGBMClassifier(n_estimators=600, learning_rate=0.05, num_leaves=self.num_leaves,
                                      monotone_constraints=mono, monotone_constraints_method="advanced" if mono else "basic",
                                      subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                                      min_child_samples=20, random_state=0, verbose=-1, n_jobs=2)
        self.clf.fit(featfn(X, self.groups), y, eval_set=[(featfn(Xv, self.groups), yv)],
                     callbacks=[lgb.early_stopping(50, verbose=False)])
        return self

    def score(self, X):
        return self.clf.predict_proba(self.featfn(X, self.groups))[:, 1]


class BLMOnly:
    """Unsupervised: mean per-char NLL under the benign-only LM."""
    name = "BLM-OneClass"

    def fit(self, X, y, Xv=None, yv=None, lm=None, **kw):
        self.lm = lm
        return self

    def score(self, X):
        return np.array([self.lm.char_nll(s).mean() for s in X])


class _LSTMNet(nn.Module):
    def __init__(self, emb=32, hid=64):
        super().__init__()
        self.emb = nn.Embedding(len(CHARS) + 1, emb, padding_idx=0)
        self.lstm = nn.LSTM(emb, hid, batch_first=True)
        self.drop = nn.Dropout(0.5)
        self.out = nn.Linear(hid, 1)

    def forward(self, x):
        h, _ = self.lstm(self.emb(x))
        return self.out(self.drop(h[:, -1])).squeeze(-1)


class _CNNNet(nn.Module):
    def __init__(self, emb=32, nf=64, ks=(2, 3, 4, 5)):
        super().__init__()
        self.emb = nn.Embedding(len(CHARS) + 1, emb, padding_idx=0)
        self.convs = nn.ModuleList([nn.Conv1d(emb, nf, k) for k in ks])
        self.fc = nn.Sequential(nn.Dropout(0.5), nn.Linear(nf * len(ks), 64), nn.ReLU(), nn.Dropout(0.5), nn.Linear(64, 1))

    def forward(self, x):
        e = self.emb(x).transpose(1, 2)
        h = torch.cat([torch.relu(c(e)).max(-1).values for c in self.convs], 1)
        return self.fc(h).squeeze(-1)


class TorchModel:
    def __init__(self, kind, epochs=8, bs=256, lr=2e-3, seed=0):
        self.kind, self.epochs, self.bs, self.lr, self.seed = kind, epochs, bs, lr, seed
        self.name = {"lstm": "LSTM", "cnn": "CharCNN"}[kind]

    def fit(self, X, y, Xv, yv, **kw):
        torch.manual_seed(self.seed)
        self.net = _LSTMNet() if self.kind == "lstm" else _CNNNet()
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr)
        lossf = nn.BCEWithLogitsLoss()
        Xt, yt = encode(X), torch.tensor(y, dtype=torch.float32)
        Xvt, yvt = encode(Xv), torch.tensor(yv, dtype=torch.float32)
        best, best_state, bad = 1e9, None, 0
        g = torch.Generator().manual_seed(self.seed)
        for ep in range(self.epochs):
            self.net.train()
            perm = torch.randperm(len(Xt), generator=g)
            for i in range(0, len(Xt), self.bs):
                idx = perm[i:i + self.bs]
                opt.zero_grad()
                l = lossf(self.net(Xt[idx]), yt[idx])
                l.backward()
                opt.step()
            self.net.eval()
            with torch.no_grad():
                vl = lossf(self.net(Xvt), yvt).item()
            if vl < best - 1e-4:
                best, bad = vl, 0
                best_state = {k: v.clone() for k, v in self.net.state_dict().items()}
            else:
                bad += 1
                if bad >= 2:
                    break
        self.net.load_state_dict(best_state)
        self.epochs_run = ep + 1
        return self

    def score(self, X):
        self.net.eval()
        out = []
        with torch.no_grad():
            Xt = encode(X)
            for i in range(0, len(Xt), 4096):
                out.append(torch.sigmoid(self.net(Xt[i:i + 4096])).numpy())
        return np.concatenate(out)

    def n_params(self):
        return sum(p.numel() for p in self.net.parameters())


class Ensemble:
    """Mean of member probabilities."""

    def __init__(self, members, name):
        self.members, self.name = members, name

    def fit(self, X, y, Xv=None, yv=None, **kw):
        for m in self.members:
            m.fit(X, y, Xv, yv, **kw)
        return self

    def score(self, X):
        return np.mean([m.score(X) for m in self.members], axis=0)
