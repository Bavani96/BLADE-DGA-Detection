"""Build the DGA / benign corpus used in the paper.

Sources (all public):
  * DGA domains: example outputs shipped with the open-source reimplementations
    in github.com/baderj/domain_generation_algorithms (read as data only).
    Suppobox is extended with our own re-implementation of its documented
    word-pair algorithm (see suppobox_domains()).
  * Benign (train/test): Alexa-ranked top-1M list (github.com/zer0h/top-1000000-domains).
  * Benign (out-of-distribution test): OpenDNS random long-tail domains
    (github.com/opendns/public-domain-lists).

Model input is the registrable label (public suffix removed) so that
family-specific TLDs (e.g. '.bazar') cannot be used as a shortcut.
"""
import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # project folder
import os, re, random, json, glob, sys
import pandas as pd
import tldextract

EXT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "ext")
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(ROOT, "data")
os.makedirs(OUT, exist_ok=True)
random.seed(42)

extract = tldextract.TLDExtract(suffix_list_urls=())  # bundled PSL snapshot, no network
DOM_RE = re.compile(r"^[a-z0-9][a-z0-9\-\.]*\.[a-z0-9\-]{2,}$")
CAP = 3000          # max domains per family (prevents a few families dominating)
MIN_FAMILY = 50     # families with fewer unique labels are dropped


def label_of(domain):
    e = extract(domain)
    lab = e.domain if e.suffix else domain.split(".")[0]
    return lab.lower()


def suppobox_domains(words_dir, n_seeds=400):
    """Our re-implementation of the Suppobox word-pair DGA (algorithm documented
    by Endgame / RSA 2015): bits of a time-derived seed are shuffled and split
    into two word indices from a 384-word list."""
    out = set()
    shuffle = [3, 9, 13, 6, 2, 4, 11, 7, 14, 1, 10, 5, 8, 12, 0]
    rng = random.Random(7)
    for wl in (1, 2, 3):
        words = [w.strip() for w in open(os.path.join(words_dir, f"words{wl}.txt"))]
        for _ in range(n_seeds):
            seed = rng.randrange(0, 2**31) >> 9
            for c in range(85):
                nr, res = seed, [0] * 16
                for i in range(15):
                    res[shuffle[i]] = nr % 2
                    nr >>= 1
                a = 0
                for i in range(7):
                    a = (a << 1) ^ res[i]
                b = 0
                for i in range(7, 15):
                    b = (b << 1) ^ res[i]
                out.add(words[a] + words[b + 0x80] + ".net")
                seed += 1
    return out


def main():
    root = os.path.join(EXT, "domain_generation_algorithms")
    fam = {}
    for path in glob.glob(os.path.join(root, "**", "*.txt"), recursive=True):
        base = os.path.basename(path)
        if base.startswith("words") or base.startswith("README"):
            continue
        family = os.path.relpath(path, root).split(os.sep)[0]
        for line in open(path, errors="ignore"):
            d = line.strip().lower()
            if DOM_RE.match(d):
                fam.setdefault(family, set()).add(d)
    fam["suppobox"] |= suppobox_domains(os.path.join(root, "suppobox"))

    rows, stats = [], {}
    for f, doms in sorted(fam.items()):
        labs = {}
        for d in doms:
            l = label_of(d)
            if len(l) >= 3:
                labs.setdefault(l, d)
        if len(labs) < MIN_FAMILY:
            stats[f] = {"raw": len(doms), "unique_labels": len(labs), "kept": 0}
            continue
        keys = sorted(labs)
        random.shuffle(keys)
        keys = keys[:CAP]
        stats[f] = {"raw": len(doms), "unique_labels": len(labs), "kept": len(keys)}
        rows += [(labs[k], k, f, 1) for k in keys]
    dga_labels = {r[1] for r in rows}

    # benign: Alexa top-1M (2016 snapshot); sample uniformly over ranks 1..1M
    alexa = [l.strip().lower() for l in open(os.path.join(EXT, "top-1000000-domains", "top-1000000-domains"))]
    seen, ben = set(), []
    for rank, d in enumerate(alexa, 1):
        if not DOM_RE.match(d):
            continue
        l = label_of(d)
        if len(l) < 3 or l in seen or l in dga_labels:
            continue
        seen.add(l)
        ben.append((d, l, "benign", 0, rank))
    random.shuffle(ben)
    n_ben = sum(s["kept"] for s in stats.values())  # balance benign with DGA total
    ben = ben[:n_ben]
    rows += [(d, l, f, y) for d, l, f, y, _ in ben]

    df = pd.DataFrame(rows, columns=["domain", "label", "family", "y"])
    df.to_csv(os.path.join(OUT, "corpus.csv"), index=False)

    # OOD benign test set: OpenDNS random (long tail) domains, unseen labels only
    ood = []
    for line in open(os.path.join(EXT, "public-domain-lists", "opendns-random-domains.txt")):
        d = line.strip().lower()
        if DOM_RE.match(d):
            l = label_of(d)
            if len(l) >= 3 and l not in seen and l not in dga_labels:
                ood.append((d, l, "benign_ood", 0))
    ood = list({o[1]: o for o in ood}.values())
    pd.DataFrame(ood, columns=["domain", "label", "family", "y"]).to_csv(
        os.path.join(OUT, "benign_ood_opendns.csv"), index=False)

    stats["_summary"] = {"dga": int(df.y.sum()), "benign": int((df.y == 0).sum()),
                         "families_kept": int(sum(1 for k, v in stats.items() if isinstance(v, dict) and v.get("kept", 0) > 0)),
                         "benign_ood": len(ood)}
    json.dump(stats, open(os.path.join(OUT, "dataset_stats.json"), "w"), indent=1)
    print(json.dumps(stats["_summary"]))
    for k, v in stats.items():
        if k != "_summary":
            print(f"{k:24s} {v}")


if __name__ == "__main__":
    main()
