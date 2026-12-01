"""Sample items for the human evaluation (before vs after the approach) and build
BLIND annotation files.

Per DATASET (default 25 posts each), for one model (default gpt-oss-20b), every
post gets these explanations, scored 0-3 by every annotator, blind:
    Baseline  ("before") = draft (step 0, text only) of the FIRST --method
    one explanation per --method ("after") = the step chosen by that method's strategy
        (--strategy NAME=threshold|incremental|deepest, default threshold with confidence >= tau=0.90;
        the paper's KG-generated is `incremental`, KG-static is `threshold`)
Identical explanations of a post are shown once (the score applies to every system
that produced it).

Sampling: only posts present in ALL methods; --eligibility picks which posts qualify:
  all      (default) any post, random over the whole dataset: the approach only continues when the model
           is uncertain, so in confident cases before == after by design and belongs in the sample
  differ   before/after explanations are not all identical (NOTE: this can also be true
           when no method explored, because the two methods have different drafts)
  explored at least one method's selected explanation used the KG (depth >= 1)
random with a fixed seed; if a dataset has fewer eligible posts it gives all it has.

Outputs (in --out-dir):
    human_eval_annotator_1.xlsx ... _N.xlsx   blind sheets (score column with 0-3 dropdown, rubric sheet)
    human_eval_annotator_1.csv  ...           same content as CSV
    human_eval_key.csv                        PRIVATE key: entry -> post id, model, dataset, system(s), depth, confidence

Usage:
    py sample_human_eval.py ^
        --method KG-generated=..\\KARMA_improved\\data\\results ^
        --method KG-static=data\\results_static ^
        --strategy KG-generated=incremental --strategy KG-static=threshold ^
        --model gpt-oss-20b --per-dataset 25 --annotators 3 --seed 42   (default layout: one row per post, A/B side by side)
Then, after annotation:  py score_human_eval.py --key ... --annotations ...
"""
from __future__ import annotations

import argparse
import csv
import random
from collections import defaultdict
from pathlib import Path

from evaluate_all import IT_DATASETS, STRATEGIES, load_judge, load_results, pick

RUBRIC = [
    ("0", "The response is not consistent with the information contained in the input text."),
    ("1", "Although the implied assumption generated is correct or partially correct, the response is generic or does not "
          "contain any explicit or implicit reference to what has been said in the input text."),
    ("2", "The implied assumption generated is partially correct and grounded in the input text."),
    ("3", "The implied assumption is correct and grounded in the input text, referencing specific phrases or faithful "
          "paraphrases that support it."),
]


def load_inputs(path: Path) -> dict[str, str]:
    import json
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            out[str(r["id"])] = r.get("input_text", "")
    return out


def write_blind_files(items, strat, out_dir, annotators, seed, rng, scatter=False):
    """items: dicts with lang, model, dataset, post_id, text, base (step), sel ({method: step}).
    Writes the blind annotator files + the private key; returns the entries."""
    rng.shuffle(items)
    entries, key_rows = [], []
    for k, it in enumerate(items, 1):
        item_id = f"{it['lang']}-{k:03d}"
        by_text = defaultdict(list)
        by_text[it["base"].get("explanation", "").strip()].append(("Baseline", it["base"]))
        for n, s in it["sel"].items():
            by_text[s.get("explanation", "").strip()].append((n, s))
        group = list(by_text.items())
        rng.shuffle(group)  # blind order of the explanations of this post
        for j, (expl, systems) in enumerate(group):
            entry_id = f"{item_id}-{chr(ord('a') + j)}"
            entries.append({"entry_id": entry_id, "item_id": item_id, "language": it["lang"],
                            "text": it["text"], "explanation": expl})
            key_rows.append({"entry_id": entry_id, "item_id": item_id, "language": it["lang"], "model": it["model"],
                             "dataset": it["dataset"], "post_id": it["post_id"],
                             "systems": "|".join(s for s, _ in systems),
                             "strategy": "|".join("draft_only" if s == "Baseline" else it.get("strat", strat)[s] for s, _ in systems),
                             "depth": "|".join(str(st.get("depth", 0)) for _, st in systems),
                             "confidence": "|".join(f"{(st.get('confidence') or 0):.3f}" for _, st in systems)})

    with (out_dir / "human_eval_key.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(key_rows[0]))
        w.writeheader()
        w.writerows(key_rows)

    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font
    from openpyxl.worksheet.datavalidation import DataValidation
    cols = ["entry_id", "language", "text", "explanation", "score", "notes"]
    for a in range(1, annotators + 1):
        order = entries[:]
        if scatter:
            # fully scattered: the explanations of one post are NOT adjacent, so annotators cannot
            # compare them side by side or guess which one is "before"/"after"
            random.Random(seed + a).shuffle(order)
        else:
            # same posts for everybody, but a different order of the posts per annotator
            post_ids = list(dict.fromkeys(e["item_id"] for e in entries))
            random.Random(seed + a).shuffle(post_ids)
            rank = {p: r for r, p in enumerate(post_ids)}
            order.sort(key=lambda e: (rank[e["item_id"]], e["entry_id"]))
        with (out_dir / f"human_eval_annotator_{a}.csv").open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.writer(f)
            w.writerow(cols)
            for e in order:
                w.writerow([e["entry_id"], e["language"], e["text"], e["explanation"], "", ""])
        wb = Workbook()
        ws = wb.active
        ws.title = "annotate"
        ws.append(cols)
        for c in ws[1]:
            c.font = Font(bold=True)
        for e in order:
            ws.append([e["entry_id"], e["language"], e["text"], e["explanation"], None, None])
        for col, width in zip("ABCDEF", (12, 9, 70, 70, 8, 30)):
            ws.column_dimensions[col].width = width
        for row in ws.iter_rows(min_row=2):
            for c in row:
                c.alignment = Alignment(wrap_text=True, vertical="top")
        dv = DataValidation(type="list", formula1='"0,1,2,3"', allow_blank=True)
        ws.add_data_validation(dv)
        dv.add(f"E2:E{len(order) + 1}")
        ws.freeze_panes = "A2"
        rb = wb.create_sheet("rubric")
        rb.append(["Score", "Meaning"])
        for r in RUBRIC:
            rb.append(list(r))
        rb.column_dimensions["B"].width = 120
        wb.save(out_dir / f"human_eval_annotator_{a}.xlsx")
    return entries



def write_paired(entries, out_dir: Path, seed: int, stem: str = "1_FOR_ANNOTATORS") -> None:
    """One row per post: Explanation A / B (/ C), each with its own score cell. The A/B order is already random
    per post (it comes from the blind entry ids); post order is shuffled. Nothing reveals which is the baseline."""
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font
    from openpyxl.utils import get_column_letter
    from openpyxl.worksheet.datavalidation import DataValidation

    posts: dict[str, dict] = {}
    for e in entries:
        pe = posts.setdefault(e["item_id"], {"item_id": e["item_id"], "language": e["language"], "text": e["text"], "expl": {}})
        pe["expl"][e["entry_id"].rsplit("-", 1)[1]] = e["explanation"]
    rows = list(posts.values())
    random.Random(seed).shuffle(rows)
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
    with (out_dir / f"{stem}.csv").open("w", encoding="utf-8-sig", newline="") as f:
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
    wb.save(out_dir / f"{stem}.xlsx")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--method", action="append", required=True, metavar="NAME=DIR")
    ap.add_argument("--strategy", action="append", default=[], metavar="NAME=STRATEGY",
                    help="selection rule of a method: " + "|".join(STRATEGIES[1:]) + " (default threshold). "
                         "'incremental' needs that method's *_LLM_eval.csv (run judge_all.py first)")
    ap.add_argument("--model", default="gpt-oss-20b", help="qwen3-8b | gemma3-4b | gpt-oss-20b")
    ap.add_argument("--per-dataset", type=int, default=25)
    ap.add_argument("--eligibility", choices=["differ", "explored", "all"], default="all",
                    help="which posts can be sampled: 'differ' = the explanations (baseline + each method) are not "
                         "all identical; 'explored' = at least one method ended at depth >= 1, i.e. its "
                         "selected explanation used the KG; 'all' = any post, random over the whole dataset (default; confident cases are identical before/after by design)")
    ap.add_argument("--include-identical", action="store_true", help="alias of --eligibility all")
    ap.add_argument("--tau", type=float, default=0.90)
    ap.add_argument("--scatter", action="store_true",
                    help="globally shuffle the entries per annotator (explanations of the same post not adjacent)")
    ap.add_argument("--layout", choices=["paired", "scattered", "rows"], default="paired",
                    help="paired (default): ONE row per post, Explanation A / B (/ C) side by side, each with its own "
                         "score cell, in random unlabelled order; rows: one row per explanation (posts grouped); "
                         "scattered: one row per explanation, globally shuffled")
    ap.add_argument("--annotators", type=int, default=3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-dir", default="data/human_eval")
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
    print("Selection per method: " + ", ".join(f"{n}={strat[n]}" for n in names))
    rng = random.Random(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    items = []  # dicts: post-level
    model = args.model
    for f in sorted(methods[names[0]].glob(f"{model}_test_*.jsonl")):
        if f.name.endswith((".failed.jsonl", ".exploration.jsonl")):
            continue
        ds = "test_" + f.stem.partition("_test_")[2]
        lang = "it" if ds in IT_DATASETS else "en"
        res, ok, judges = {}, True, {}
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
            print(f"[WARN] {model}/{ds}: missing in some method -> skipped")
            continue
        texts = load_inputs(f)
        elig = []
        for i in sorted(set.intersection(*[set(v) for v in res.values()])):
            if not all(res[n][i] for n in names) or not texts.get(i):
                continue
            base = pick(res[names[0]][i], "draft_only", args.tau)
            sel = {n: pick(res[n][i], strat[n], args.tau, judges.get(n), i) for n in names}
            expls = {base.get("explanation", "").strip()} | {s.get("explanation", "").strip() for s in sel.values()}
            if "" in expls:
                continue
            explored = any(st.get("depth", 0) > 0 for st in sel.values())
            mode = "all" if args.include_identical else args.eligibility
            if mode == "all" or (mode == "differ" and len(expls) >= 2) or (mode == "explored" and explored):
                elig.append((i, base, sel))
        rng.shuffle(elig)
        take = elig[:args.per_dataset]
        print(f"{ds} ({lang}): {len(elig)} eligible posts -> sampled {len(take)}")
        for i, base, sel in take:
            items.append({"lang": lang, "model": model, "dataset": ds, "post_id": i, "text": texts[i],
                          "base": base, "sel": sel})
    if not items:
        raise SystemExit("No eligible posts found -- check --method directories, --model and file names.")

    entries = write_blind_files(items, strat, out_dir, args.annotators, args.seed, rng, scatter=(args.scatter or args.layout == "scattered"))
    if args.layout == "paired":
        for a in range(1, args.annotators + 1):
            for ext in ("xlsx", "csv"):
                (out_dir / f"human_eval_annotator_{a}.{ext}").unlink(missing_ok=True)
            write_paired(entries, out_dir, args.seed + a, f"human_eval_annotator_{a}")
    print(f"\n{len(items)} posts, {len(entries)} explanations to score per annotator.")
    print(f"Files in {out_dir}: human_eval_annotator_1..{args.annotators}.xlsx/.csv (blind) and human_eval_key.csv (PRIVATE)")


if __name__ == "__main__":
    main()
