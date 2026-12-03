"""Feature extractors for DGA detection.

Three groups:
  LEX  - classic lexical statistics of the label (length, entropy, ratios, runs)
  BLM  - benign-anchored language-model statistics: per-character negative
         log-likelihood under a character n-gram model fitted ONLY on benign
         training labels (family-agnostic by construction)
  WRD  - dictionary segmentation statistics (wordfreq English vocabulary,
         independent of any DGA wordlist)
"""
import math, re
from collections import Counter, defaultdict
from functools import lru_cache
import numpy as np
from wordfreq import top_n_list, zipf_frequency

VOWELS = set("aeiou")
LEX_NAMES = ["len", "entropy", "digit_ratio", "vowel_ratio", "consonant_ratio",
             "hyphen_cnt", "uniq_char_ratio", "max_cons_run", "max_digit_run",
             "max_vowel_run", "digit_letter_switches", "repeat_char_ratio",
             "hex_only", "starts_digit"]


def _max_run(s, pred):
    best = cur = 0
    for ch in s:
        cur = cur + 1 if pred(ch) else 0
        best = max(best, cur)
    return best


def lex_features(s):
    n = len(s)
    c = Counter(s)
    ent = -sum(v / n * math.log2(v / n) for v in c.values())
    digits = sum(ch.isdigit() for ch in s)
    vow = sum(ch in VOWELS for ch in s)
    letters = sum(ch.isalpha() for ch in s)
    switches = sum(1 for a, b in zip(s, s[1:]) if a.isdigit() != b.isdigit() and a != "-" and b != "-")
    return [n, ent, digits / n, vow / n, (letters - vow) / n, s.count("-"), len(c) / n,
            _max_run(s, lambda ch: ch.isalpha() and ch not in VOWELS),
            _max_run(s, str.isdigit), _max_run(s, lambda ch: ch in VOWELS),
            switches / n, sum(v - 1 for v in c.values()) / n,
            float(bool(re.fullmatch(r"[0-9a-f]+", s))), float(s[0].isdigit())]


class CharNgramLM:
    """Interpolated (Jelinek-Mercer style, absolute-discount free) char n-gram LM."""

    def __init__(self, order=4, lambdas=(0.4, 0.3, 0.2, 0.1)):
        self.order, self.lambdas = order, lambdas
        self.counts = [defaultdict(Counter) for _ in range(order)]
        self.V = 40

    def fit(self, labels):
        for s in labels:
            t = "^" * (self.order - 1) + s + "$"
            for i in range(self.order - 1, len(t)):
                for k in range(self.order):  # k = context length
                    ctx = t[i - k:i]
                    self.counts[k][ctx][t[i]] += 1
        self.tot = [{ctx: sum(c.values()) for ctx, c in cnt.items()} for cnt in self.counts]
        return self

    def _p(self, ctxfull, ch):
        p = 0.0
        for j, k in enumerate(range(self.order - 1, -1, -1)):
            ctx = ctxfull[len(ctxfull) - k:] if k else ""
            tot = self.tot[k].get(ctx, 0)
            pk = (self.counts[k][ctx][ch] + 0.1) / (tot + 0.1 * self.V) if tot else 1.0 / self.V
            p += self.lambdas[j] * pk
        return p

    def char_nll(self, s):
        t = "^" * (self.order - 1) + s + "$"
        return np.array([-math.log(self._p(t[i - self.order + 1:i], t[i])) for i in range(self.order - 1, len(t))])


BLM_NAMES = ["blm_mean", "blm_max", "blm_std", "blm_p90", "blm_sum", "blm_worst3"]


def blm_features(lm, s):
    v = lm.char_nll(s)
    return [v.mean(), v.max(), v.std(), np.percentile(v, 90), v.sum(), np.sort(v)[-3:].mean()]


# ---- dictionary segmentation -------------------------------------------------
_VOCAB = None


def vocab():
    global _VOCAB
    if _VOCAB is None:
        _VOCAB = {w for w in top_n_list("en", 50000) if w.isalpha() and (len(w) >= 3 or w in {"a", "i", "my", "go", "me", "we", "up", "on", "in", "to", "of"})}
    return _VOCAB


@lru_cache(maxsize=None)
def _zipf(w):
    return zipf_frequency(w, "en")


def segment(s):
    """DP segmentation maximising covered characters, then fewer words.
    Returns list of (token, is_word)."""
    V = vocab()
    n = len(s)
    best = [(0, 0, None)] * (n + 1)  # (covered, -nwords, backptr)
    best[0] = (0, 0, None)
    for i in range(1, n + 1):
        cand = (best[i - 1][0], best[i - 1][1] - 1, (i - 1, False))
        for j in range(max(0, i - 20), i):
            w = s[j:i]
            if w in V:
                c = (best[j][0] + (i - j), best[j][1] - 1, (j, True))
                if c[:2] > cand[:2]:
                    cand = c
        best[i] = cand
    toks, i = [], n
    while i > 0:
        j, isw = best[i][2]
        toks.append((s[j:i], isw))
        i = j
    toks.reverse()
    # merge consecutive non-word chars
    merged = []
    for t, w in toks:
        if merged and not w and not merged[-1][1]:
            merged[-1] = (merged[-1][0] + t, False)
        else:
            merged.append((t, w))
    return merged


WRD_NAMES = ["wrd_coverage", "wrd_count", "wrd_mean_len", "wrd_mean_zipf", "wrd_min_zipf",
             "wrd_nonword_chunks", "wrd_longest"]


def wrd_features(s):
    letters = s.replace("-", "")
    toks = segment(re.sub(r"[^a-z]", "-", s).replace("-", "")) if letters else []
    words = [t for t, w in toks if w]
    cov = sum(len(w) for w in words) / max(1, len(letters))
    z = [_zipf(w) for w in words]
    return [cov, len(words), np.mean([len(w) for w in words]) if words else 0.0,
            np.mean(z) if z else 0.0, min(z) if z else 0.0,
            sum(1 for t, w in toks if not w), max([len(w) for w in words], default=0)]


def build_matrix(labels, lm=None, groups=("lex", "blm", "wrd")):
    rows = []
    for s in labels:
        r = []
        if "lex" in groups:
            r += lex_features(s)
        if "blm" in groups:
            r += blm_features(lm, s)
        if "wrd" in groups:
            r += wrd_features(s)
        rows.append(r)
    return np.asarray(rows, dtype=np.float32)


def names(groups=("lex", "blm", "wrd")):
    out = []
    if "lex" in groups: out += LEX_NAMES
    if "blm" in groups: out += BLM_NAMES
    if "wrd" in groups: out += WRD_NAMES
    return out
