"""Blind human-evaluation set made ONLY of posts where the approach actually explored
(its selected explanation used the KG, depth >= 1), to test whether the approach had an effect.

  * one model (default qwen3-8b);
  * exactly --n-it Italian and --n-en English posts (default 50 + 50): 25 per dataset, and if a
    dataset has fewer eligible posts the shortfall is taken from the OTHER dataset of the same language
    (EN: SBIC + IHC, IT: Open-Stereotypes + ImplicIT-Mis); if a language still cannot reach its quota the
    script stops and says how many are available (--allow-fewer to continue anyway);
  * every post shows the text-only baseline (draft of the FIRST --method) and the explanation selected by
    each --method; identical explanations are shown once;
  * fully BLIND: no system names, no depth/confidence/triples; the explanations of a post are NOT adjacent
    (globally shuffled, different order per annotator) so nobody can tell which one is "before"/"after";
    the PRIVATE key (human_eval_key.csv) maps every entry back to its system.

"explored" is decided with --explored-by: by default the FIRST --method (KG-generated: its selected explanation
has depth >= 1); or any (at least one method explored), all (every method explored), or a method NAME.

Usage:
    py sample_explored_eval.py ^
        --method KG-generated=..\\\\KARMA_improved\\\\data\\\\results ^
        --method KG-static=data\\\\results_static ^
        --strategy KG-generated=incremental --strategy KG-static=threshold ^
        --model qwen3-8b --seed 42
Score the filled files with score_human_eval.py (same key format).
"""
from __future__ import annotations

import argparse
import random
from pathlib import Path

from evaluate_all import IT_DATASETS, STRATEGIES, load_judge, load_results, pick
from sample_human_eval import RUBRIC, load_inputs, write_blind_files


def write_paired(entries, out_dir: Path, seed: int) -> None:
    """One row per post: Explanation A / B (/ C), each with its own score cell. The A/B order is already random
    per post (it comes from the blind entry ids); post order is shuffled. Nothing reveals which is the baseline."""
    import csv
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font
    from openpyxl.utils import get_column_letter
    from openpyxl.worksheet.datavalidation import DataValidation

    posts: dict[str, dict] = {}
    for e in entries:
        pe = posts.setdefault(e["item_id"], {"item_id": e["item_id"], "language": e["language"], "text": e["text"], "expl": {}})
        pe["expl"][e["entry_id"].rsplit("-", 1)[1]] = e["explanation"]
    rows = list(posts.values())
    random.Random(seed + 1).shuffle(rows)
    letters = sorted({l for r in rows for l in r["expl"]})
    cols = ["item_id", "language", "text"]
    for l in letters:
        cols += [f"explanation_{l.upper()}", f"score_{l.upper()}"]
    cols.append("notes")
    data = []
    for r in rows:
        row = [r["item_id"], r["language"], r["text"]]
        for l in letters:
            row += [r["expl"].get(l, ""), None]
        data.append(row + [None])
    with (out_dir / "1_FOR_ANNOTATORS.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        w.writerows([[("" if v is None else v) for v in row] for row in data])
    wb = Workbook()
    ws = wb.active
    ws.title = "annotate"
    ws.append(cols)
    for c in ws[1]:
        c.font = Font(bold=True)
    for row in data:
        ws.append(row)
    for i, c in enumerate(cols, 1):
        ws.column_dimensions[get_column_letter(i)].width = 70 if c == "text" or c.startswith("explanation") else (8 if c.startswith("score") else 11)
    for row in ws.iter_rows(min_row=2):
        for c in row:
            c.alignment = Alignment(wrap_text=True, vertical="top")
    dv = DataValidation(type="list", formula1='"0,1,2,3"', allow_blank=True)
    ws.add_data_validation(dv)
    for i, c in enumerate(cols, 1):
        if c.startswith("score"):
            dv.add(f"{get_column_letter(i)}2:{get_column_letter(i)}{len(data) + 1}")
    ws.freeze_panes = "D2"
    rb = wb.create_sheet("rubric")
    rb.append(["Score", "Meaning"])
    for r in RUBRIC:
        rb.append(list(r))
    rb.column_dimensions["B"].width = 120
    wb.save(out_dir / "1_FOR_ANNOTATORS.xlsx")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--method", action="append", required=True, metavar="NAME=DIR")
    ap.add_argument("--strategy", action="append", default=[], metavar="NAME=STRATEGY",
                    help="|".join(STRATEGIES[1:]) + " (default threshold); incremental needs *_LLM_eval.csv")
    ap.add_argument("--explored-by", default=None,
                    help="any | all | <method name>; default: the FIRST --method (e.g. KG-generated)")
    ap.add_argument("--model", default="qwen3-8b")
    ap.add_argument("--n-en", type=int, default=50)
    ap.add_argument("--n-it", type=int, default=50)
    ap.add_argument("--per-dataset", type=int, default=25)
    ap.add_argument("--allow-fewer", action="store_true")
    ap.add_argument("--fill-with", choices=["none", "deepest"], default="none",
                    help="if a language lacks posts where the selected explanation is explored, complete the quota "
                         "with posts that were explored but whose selected step stayed the draft, showing the DEEPEST "
                         "explanation instead (marked 'deepest-fill' in the key; use with care when reporting)")
    ap.add_argument("--tau", type=float, default=0.90)
    ap.add_argument("--layout", choices=["paired", "scattered"], default="paired",
                    help="paired (default): one row per post with Explanation A and B side by side (random order, "
                         "unlabelled); scattered: one row per explanation, globally shuffled")
    ap.add_argument("--annotators", type=int, default=1,
                    help="1 (default) = ONE shared blind file; N>1 = N copies with different post order")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-dir", default="data/human_eval_explored")
    args = ap.parse_args()

    methods = {}
    for m in args.method:
        name, _, d = m.partition("=")
        methods[name.strip()] = Path(d.strip())
    names = list(methods)
    strat = {n: "threshold" for n in names}
    for sv in args.strategy:
        n, _, st = sv.partition("=")
        if n.strip() not in methods or st.strip() not in STRATEGIES[1:]:
            raise SystemExit(f"--strategy {sv!r}: use NAME=<{'|'.join(STRATEGIES[1:])}> with NAME among {names}")
        strat[n.strip()] = st.strip()
    if args.explored_by is None:
        args.explored_by = names[0]
    if args.explored_by not in ("any", "all", *names):
        raise SystemExit(f"--explored-by must be any, all or one of {names}")
    print("Selection per method: " + ", ".join(f"{n}={strat[n]}" for n in names) + f"; explored-by={args.explored_by}")

    rng = random.Random(args.seed)
    pool: dict[str, list] = {}  # dataset -> eligible posts (shuffled)
    pool2: dict[str, list] = {}  # dataset -> fill posts (explored, selection stayed at the draft)
    for f in sorted(methods[names[0]].glob(f"{args.model}_test_*.jsonl")):
        if f.name.endswith((".failed.jsonl", ".exploration.jsonl")):
            continue
        ds = "test_" + f.stem.partition("_test_")[2]
        lang = "it" if ds in IT_DATASETS else "en"
        res, judges, ok = {}, {}, True
        for nme, d in methods.items():
            p = d / f.name
            if not p.exists():
                ok = False
                break
            res[nme] = load_results(p)
            if strat[nme] == "incremental":
                judges[nme] = load_judge(d / f"{f.stem}_LLM_eval.csv")
                if not judges[nme]:
                    raise SystemExit(f"{nme} uses 'incremental' but {f.stem}_LLM_eval.csv is missing/empty in {d} "
                                     f"-- run judge_all.py on that folder first.")
        if not ok:
            print(f"[WARN] {args.model}/{ds}: missing in some method -> skipped")
            continue
        texts = load_inputs(f)
        elig, fill = [], []
        for i in sorted(set.intersection(*[set(v) for v in res.values()])):
            if not all(res[n][i] for n in names) or not texts.get(i):
                continue
            base = pick(res[names[0]][i], "draft_only", args.tau)
            sel = {n: pick(res[n][i], strat[n], args.tau, judges.get(n), i) for n in names}
            if any(not s.get("explanation", "").strip() for s in [base, *sel.values()]):
                continue
            deep = {n: s.get("depth", 0) > 0 for n, s in sel.items()}
            ok_exp = (any(deep.values()) if args.explored_by == "any"
                      else all(deep.values()) if args.explored_by == "all" else deep[args.explored_by])
            if ok_exp and args.explored_by in names and \
                    sel[args.explored_by]["explanation"].strip() == base["explanation"].strip():
                ok_exp = False   # went deeper but the text did not change: no before/after contrast to evaluate
            if not ok_exp and args.explored_by in names and len(res[args.explored_by][i]) > 1:
                dp = pick(res[args.explored_by][i], "deepest", args.tau)
                if dp.get("depth", 0) > 0 and dp.get("explanation", "").strip() != base["explanation"].strip():
                    s2 = dict(sel)
                    s2[args.explored_by] = dp
                    fill.append({"lang": lang, "model": args.model, "dataset": ds, "post_id": i, "text": texts[i],
                                 "base": base, "sel": s2, "strat": {**strat, args.explored_by: "deepest-fill"}})
            if ok_exp:
                elig.append({"lang": lang, "model": args.model, "dataset": ds, "post_id": i, "text": texts[i],
                             "base": base, "sel": sel})
        rng.shuffle(elig)
        rng.shuffle(fill)
        pool[ds], pool2[ds] = elig, fill
        print(f"{ds} ({lang}): {len(elig)} posts with exploration adopted" + (f" (+{len(fill)} fill candidates)" if fill else ""))

    items = []
    for lang, quota in (("it", args.n_it), ("en", args.n_en)):
        dss = sorted(d for d in pool if (d in IT_DATASETS) == (lang == "it"))
        take = {d: 0 for d in dss}
        # 25 per dataset first, then top up from whichever dataset of the language still has posts
        for d in dss:
            take[d] = min(args.per_dataset, len(pool[d]), quota)
        short = quota - sum(take.values())
        while short > 0:
            spare = [d for d in dss if take[d] < len(pool[d])]
            if not spare:
                break
            d = max(spare, key=lambda x: len(pool[x]) - take[x])
            take[d] += 1
            short -= 1
        total = sum(take.values())
        take2 = {d: 0 for d in dss}
        if args.fill_with == "deepest":
            short = quota - total
            while short > 0:
                spare = [d for d in dss if take2[d] < len(pool2[d])]
                if not spare:
                    break
                d = max(spare, key=lambda x: len(pool2[x]) - take2[x])
                take2[d] += 1
                short -= 1
            total += sum(take2.values())
        print(f"[{lang}] quota {quota}: " + ", ".join(f"{d}={take[d]}" + (f"(+{take2[d]} fill)" if take2[d] else "") for d in dss) + f" -> {total}")
        if total < quota and not args.allow_fewer:
            raise SystemExit(f"Only {total} eligible {lang.upper()} posts for a quota of {quota}. "
                             f"Use --explored-by any, add more results, or --allow-fewer.")
        for d in dss:
            items += pool[d][:take[d]] + pool2[d][:take2[d]]

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    entries = write_blind_files(items, strat, out_dir, args.annotators, args.seed, rng, scatter=True)
    if args.layout == "paired":
        args.annotators = 1
        for ext in ("xlsx", "csv"):
            (out_dir / f"human_eval_annotator_1.{ext}").unlink(missing_ok=True)
        write_paired(entries, out_dir, args.seed)
        (out_dir / "human_eval_key.csv").replace(out_dir / "2_KEY_PRIVATE.csv")
        files = "1_FOR_ANNOTATORS.xlsx (/.csv, blind, A/B side by side: give this to the annotators) and 2_KEY_PRIVATE.csv (KEEP)"
    elif args.annotators == 1:   # exactly two files: the blind one for annotators + the private key
        for ext in ("xlsx", "csv"):
            (out_dir / f"human_eval_annotator_1.{ext}").replace(out_dir / f"1_FOR_ANNOTATORS.{ext}")
        (out_dir / "human_eval_key.csv").replace(out_dir / "2_KEY_PRIVATE.csv")
        files = "1_FOR_ANNOTATORS.xlsx (/.csv, blind: give this to the annotators) and 2_KEY_PRIVATE.csv (KEEP, never share)"
    else:
        files = f"human_eval_annotator_1..{args.annotators}.xlsx/.csv (blind) and human_eval_key.csv (PRIVATE)"
    n_it = sum(1 for i in items if i["lang"] == "it")
    print(f"\n{len(items)} posts ({n_it} IT / {len(items) - n_it} EN), {len(entries)} explanations to score per annotator.")
    print(f"Files in {out_dir}: {files}")


if __name__ == "__main__":
    main()
