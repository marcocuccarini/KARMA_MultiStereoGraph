"""Statistical significance of the LLM-as-judge (GPT-4o, 0-3 groundedness) scores. Reads ONLY the results .jsonl and
<model>_<dataset>_LLM_eval.csv files -- no gold file, no BERTScore, no model downloads.

Questions answered, per language/model (and per dataset in the CSV), paired on the SAME rows:
  A. does exploration help?   step k vs step 0 (draft) on every row that reached step k   [no selection rule -> not circular]
  B. selection strategies vs the draft: deepest, threshold (confidence >= tau), incremental
     NB incremental picks steps using the judge itself -> its judge score is optimistic by construction
  C. method vs method (e.g. KG-generated vs KG-static) at the same strategy, if several --method are given
For each comparison: mean A / mean B, difference, 95% bootstrap CI, paired t-test (main), Wilcoxon and sign-flip
permutation (robustness), Cohen's dz, wins/losses/ties, Holm correction per family.

    py judge_significance.py --method KG-generated=data\\results
    py judge_significance.py --method KG-generated=data\\results --method KG-static=data\\results_static
    py judge_significance.py --method KG-generated=data\\results --models qwen3-8b
Output: data/judge_significance.csv (all tests) + readable tables on screen.
Only rows whose steps are ALL judged are used (a half-finished judge never biases the walk).
"""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

from evaluate_all import IT_DATASETS, holm, load_judge, load_results, paired_test, pick


def sig(p):
    return "" if p is None else "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "ns"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--method", action="append", required=True, metavar="NAME=DIR")
    ap.add_argument("--models", nargs="+")
    ap.add_argument("--tau", type=float, default=0.90)
    ap.add_argument("--max-step", type=int, default=3, help="largest step compared against the draft")
    ap.add_argument("--bootstrap", type=int, default=10000)
    ap.add_argument("--output", default="data/judge_significance.csv")
    args = ap.parse_args()
    methods = {}
    for m in args.method:
        n, _, d = m.partition("=")
        methods[n.strip()] = Path(d.strip())

    # per (method, model, dataset): {id: {"steps": {depth: score}, "sel": {strategy: score}}}
    data: dict = {}
    for name, d in methods.items():
        for f in sorted(d.glob("*.jsonl")):
            if f.name.endswith((".failed.jsonl", ".exploration.jsonl")):
                continue
            model, _, ds = f.stem.partition("_test_")
            if not ds or (args.models and model not in args.models):
                continue
            ds = "test_" + ds
            jd = load_judge(d / f"{f.stem}_LLM_eval.csv")
            if not jd:
                print(f"[WARN] {name}/{model}/{ds}: no judge scores ({f.stem}_LLM_eval.csv) -> skipped")
                continue
            res, rows, partial = load_results(f), {}, 0
            for rid, steps in res.items():
                if not steps:
                    continue
                if not all((rid, s.get("depth", 0)) in jd for s in steps):
                    partial += 1
                    continue
                sc = {s.get("depth", 0): jd[(rid, s.get("depth", 0))] for s in steps}
                sel = {}
                for strat in ("draft_only", "deepest", "threshold", "incremental", "entropy_incremental"):
                    ch = pick(steps, strat, args.tau, jd, rid)
                    sel[strat] = jd[(rid, ch.get("depth", 0))]
                rows[rid] = {"steps": sc, "sel": sel}
            if partial:
                print(f"[INFO] {name}/{model}/{ds}: {partial} rows with unfinished judge left out ({len(rows)} used)")
            data[(name, model, ds)] = rows
    if not data:
        raise SystemExit("No judge scores found: check the folders contain <model>_<dataset>_LLM_eval.csv.")

    # build comparisons
    tests = []

    def add(scope, group, model, kind, A, B, pairs):
        if len(pairs) < 5:
            return
        a, b = [x for x, _ in pairs], [y for _, y in pairs]
        t = paired_test(a, b, args.bootstrap)
        t["wins"] = sum(x > y for x, y in pairs)
        t["losses"] = sum(x < y for x, y in pairs)
        t["ties"] = sum(x == y for x, y in pairs)
        tests.append({"scope": scope, "group": group, "model": model, "kind": kind, "A": A, "B": B, **t})

    scopes = defaultdict(lambda: defaultdict(list))  # (scope, group, model) -> method -> [rows keyed by (ds,id)]
    for (name, model, ds), rows in data.items():
        lang = "it" if ds in IT_DATASETS else "en"
        for rid, r in rows.items():
            for scope, group in (("dataset", ds), ("lang", lang)):
                scopes[(scope, group, model)][name].append(((ds, rid), r))

    for (scope, group, model), by_m in sorted(scopes.items()):
        for name, lst in by_m.items():
            for k in range(1, args.max_step + 1):  # A. step k vs draft
                add(scope, group, model, "A step vs draft", f"{name}/step{k}", f"{name}/step0",
                    [(r["steps"][k], r["steps"][0]) for _, r in lst if k in r["steps"]])
            for strat in ("deepest", "threshold", "incremental", "entropy_incremental"):  # B. strategy vs draft
                add(scope, group, model, "B strategy vs draft", f"{name}/{strat}", f"{name}/draft_only",
                    [(r["sel"][strat], r["sel"]["draft_only"]) for _, r in lst])
        names = sorted(by_m)
        for i, m1 in enumerate(names):  # C. method vs method
            for m2 in names[i + 1:]:
                d1, d2 = dict(by_m[m1]), dict(by_m[m2])
                common = sorted(set(d1) & set(d2))
                for strat in ("draft_only", "deepest", "threshold", "incremental", "entropy_incremental"):
                    add(scope, group, model, "C method vs method", f"{m1}/{strat}", f"{m2}/{strat}",
                        [(d1[k]["sel"][strat], d2[k]["sel"][strat]) for k in common])

    for scope in ("lang", "dataset"):  # Holm per (scope, kind) family
        for kind in sorted({t["kind"] for t in tests}):
            ix = [i for i, t in enumerate(tests) if t["scope"] == scope and t["kind"] == kind]
            for i, p in zip(ix, holm([tests[i]["p_t"] for i in ix])):
                tests[i]["p_holm"], tests[i]["sig"] = p, sig(p)

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    fields = ["scope", "group", "model", "kind", "A", "B", "n", "mean_a", "mean_b", "diff", "ci_lo", "ci_hi",
              "p_t", "p_perm", "p_wilcoxon", "p_holm", "sig", "cohen_dz", "wins", "losses", "ties"]
    with out.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(tests)

    print("\nLLM-as-judge significance (0-3 scale; diff = A - B; 95% bootstrap CI; paired t-test p, Holm-adjusted;"
          " * p<.05 ** p<.01 *** p<.001 ns)")
    print(f"{'lang':<4} {'model':<12} {'A':<28} {'B':<26} {'n':>5} {'meanA':>6} {'meanB':>6} {'diff':>7} "
          f"{'95% CI':>16} {'W/L/T':>12} {'p_holm':>8} {'dz':>6}")
    for kind in sorted({t['kind'] for t in tests}):
        print(f"\n-- {kind}")
        for t in tests:
            if t["scope"] != "lang" or t["kind"] != kind:
                continue
            ci = f"[{t['ci_lo']:+.2f},{t['ci_hi']:+.2f}]"
            dz = f"{t['cohen_dz']:+.2f}" if t.get("cohen_dz") is not None else "-"
            print(f"{t['group']:<4} {t['model']:<12} {t['A']:<28} {t['B']:<26} {t['n']:>5} {t['mean_a']:>6.2f} "
                  f"{t['mean_b']:>6.2f} {t['diff']:>+7.3f} {ci:>16} {t['wins']}/{t['losses']}/{t['ties']:>5} "
                  f"{t['p_holm']:>8.4f} {dz:>6} {t['sig']}")
    print("\nNB: 'incremental vs draft' is optimistic by design (the judge chooses the step). Read block A for the clean test.")
    print(f"All tests (per dataset too) -> {out}")


if __name__ == "__main__":
    main()
