"""Aggregate the filled-in annotation files: mean/std per system and language, plus
inter-annotator agreement (quadratic-weighted Cohen's kappa, pairwise, and mean).

Usage:
    py score_human_eval.py --key data\\human_eval\\human_eval_key.csv ^
        --annotations data\\human_eval\\human_eval_annotator_1.xlsx data\\human_eval\\human_eval_annotator_2.xlsx data\\human_eval\\human_eval_annotator_3.xlsx
(.csv files work too.)  A score applies to every system listed in the key for that entry.
"""
from __future__ import annotations

import argparse
import csv
import itertools
import statistics
from collections import defaultdict
from pathlib import Path


def read_scores(path: Path) -> dict[str, int]:
    out = {}
    if path.suffix.lower() == ".xlsx":
        from openpyxl import load_workbook
        ws = load_workbook(path, data_only=True)["annotate"]
        rows = list(ws.iter_rows(values_only=True))
        head = list(rows[0])
        if "entry_id" in head:
            ie, isc = head.index("entry_id"), head.index("score")
            data = [(r[ie], r[isc]) for r in rows[1:]]
        else:  # paired layout: item_id, explanation_A, score_A, explanation_B, score_B ...
            ii = head.index("item_id")
            data = [(f"{r[ii]}-{h[-1].lower()}", r[j]) for r in rows[1:] for j, h in enumerate(head)
                    if h and str(h).startswith("score_")]
    else:
        with path.open(encoding="utf-8-sig", newline="") as f:
            rd = list(csv.DictReader(f))
            if rd and "entry_id" not in rd[0]:
                data = [(f"{r['item_id']}-{h[-1].lower()}", r[h]) for r in rd for h in r if h.startswith("score_")]
            else:
                data = [(r["entry_id"], r["score"]) for r in rd]
    for eid, sc in data:
        try:
            v = int(float(sc))
        except (TypeError, ValueError):
            continue
        if 0 <= v <= 3 and eid:
            out[str(eid)] = v
    return out


def weighted_kappa(a: list[int], b: list[int], k: int = 4) -> float:
    n = len(a)
    if n == 0:
        return float("nan")
    O = [[0.0] * k for _ in range(k)]
    for x, y in zip(a, b):
        O[x][y] += 1
    ra = [sum(O[i]) for i in range(k)]
    cb = [sum(O[i][j] for i in range(k)) for j in range(k)]
    num = den = 0.0
    for i in range(k):
        for j in range(k):
            w = (i - j) ** 2 / (k - 1) ** 2
            num += w * O[i][j]
            den += w * ra[i] * cb[j] / n
    return 1.0 - num / den if den else float("nan")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--key", required=True)
    ap.add_argument("--annotations", nargs="+", required=True)
    args = ap.parse_args()

    key = {r["entry_id"]: r for r in csv.DictReader(open(args.key, encoding="utf-8", newline=""))}
    ann = [read_scores(Path(p)) for p in args.annotations]
    for p, a in zip(args.annotations, ann):
        print(f"{Path(p).name}: {len(a)}/{len(key)} entries scored")

    # per system / language: every annotator's score for every entry the system produced
    by_sys = defaultdict(list)
    for eid, k in key.items():
        for s in k["systems"].split("|"):
            for a in ann:
                if eid in a:
                    by_sys[(k["language"], s)].append(a[eid])
    print("\nlanguage | system | n scores | mean | std")
    for (lang, s), v in sorted(by_sys.items()):
        print(f"{lang:>8} | {s:<22} | {len(v):>8} | {statistics.fmean(v):.2f} | {statistics.pstdev(v):.2f}")

    # significance: per post, mean over annotators of each system's score; paired by post
    from evaluate_all import holm, paired_test
    post = defaultdict(lambda: defaultdict(list))   # (lang, item) -> system -> scores
    for eid, k in key.items():
        for s in k["systems"].split("|"):
            for a in ann:
                if eid in a:
                    post[(k["language"], k["item_id"])][s].append(a[eid])
    systems = sorted({s for (_, _), d in post.items() for s in d})
    res = []
    for lang in ("en", "it", "all"):
        for i, A in enumerate(systems):
            for B in systems[i + 1:]:
                pr = [(statistics.fmean(d[A]), statistics.fmean(d[B])) for (l, _), d in post.items()
                      if (lang == "all" or l == lang) and A in d and B in d]
                if len(pr) >= 5:
                    res.append((lang, A, B, paired_test([a for a, _ in pr], [b for _, b in pr])))
    if res:
        ph = holm([r[3].get("p_t") for r in res])
        print("\nSignificance (paired by post, score = mean over annotators; diff = A - B; 95% bootstrap CI; "
              "paired t-test, Holm-adjusted; Wilcoxon for robustness)")
        print(f"{'lang':<5} {'A':<18} {'B':<18} {'n':>4} {'mean A':>7} {'mean B':>7} {'diff':>7} {'95% CI':>17} {'p_holm':>8} {'p_wilc':>8}")
        for (lang, A, B, t), p in zip(res, ph):
            ci = f"[{t['ci_lo']:+.2f},{t['ci_hi']:+.2f}]"
            w = f"{t['p_wilcoxon']:.4f}" if t.get("p_wilcoxon") is not None else "-"
            star = "***" if p < .001 else "**" if p < .01 else "*" if p < .05 else "ns"
            print(f"{lang:<5} {A:<18} {B:<18} {t['n']:>4} {t['mean_a']:>7.2f} {t['mean_b']:>7.2f} {t['diff']:>+7.2f} {ci:>17} {p:>8.4f} {w:>8} {star}")
    print("\nInter-annotator agreement (quadratic-weighted Cohen's kappa)")
    for lang in ("en", "it"):
        ids = [e for e, k in key.items() if k["language"] == lang]
        ks = []
        for (i, a), (j, b) in itertools.combinations(enumerate(ann, 1), 2):
            common = [e for e in ids if e in a and e in b]
            kap = weighted_kappa([a[e] for e in common], [b[e] for e in common])
            ks.append(kap)
            print(f"  {lang}  annotator {i} vs {j}: {kap:.3f} (n={len(common)})")
        if ks:
            print(f"  {lang}  mean: {statistics.fmean(ks):.3f}")


if __name__ == "__main__":
    main()
