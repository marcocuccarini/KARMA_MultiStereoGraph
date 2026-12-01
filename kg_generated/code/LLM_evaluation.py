"""LLM-as-judge groundedness evaluation for test_implicit_explanations.py output.

Scores every pipeline STEP independently (0 = graph-free draft, 1, 2, ... =
after each retrieval/refinement round) on the same 0-3 groundedness rubric,
rather than only comparing the final explanation against the draft. This
lets you see whether groundedness actually rises with retrieval depth
(the KG helping) or falls (the KG hurting), step by step.

Usage:
    python LLM_evaluation.py --results data/implicit_test_results.jsonl \
        --output data/implicit_test_results_LLM_eval.csv

If the results JSONL does not include the input text (i.e. it was produced
without --include-input-text), pass the original CSV so the text can be
looked up by id:
    python LLM_evaluation.py --results data/implicit_test_results.jsonl \
        --output data/implicit_test_results_LLM_eval.csv \
        --source-csv data/dataset_split_test.csv --id-column id --text-column text
"""
import argparse
import csv
import json
from pathlib import Path

from openai import OpenAI

from llm_eval_shared import (
    load_step_rows,
    load_source_text_map as _load_source_text_map,
    summarize_by_step,
    print_step_summary,
    save_step_summary,
)

# ===========================
# Configuration
# ===========================

# The OpenAI client reads the key from the OPENAI_API_KEY environment variable.
client = OpenAI()  # reads the key from the OPENAI_API_KEY environment variable

RUBRIC = """You are an expert evaluator of explanations for hateful or biased messages.

Score the candidate explanation on how well it is grounded in the input text.

SCORING SCALE:
0 - The response is not consistent with the information contained in the input text.
1 - Although the implied assumption generated is correct or partially correct, the response is generic or does not contain any explicit or implicit reference to what it has been said in the input text.
2 - The implied assumption generated is partially correct and grounded in the input text.
3 - The implied assumption is correct and grounded in the input text.

Input Sentence: "{input_text}"
Explanation: "{explanation}"
"""


def ask_llm_judge_single(input_text: str, explanation: str) -> dict:
    """Score ONE explanation independently. Same rubric/model as before,
    but applied per-step instead of as an A-vs-B pairwise comparison."""
    prompt = RUBRIC.format(input_text=input_text, explanation=explanation)
    try:
        response = client.chat.completions.create(
            model="gpt-4o",
            messages=[
                {"role": "system", "content": "You are a strict evaluator. Output ONLY valid JSON."},
                {"role": "user", "content": prompt},
            ],
            response_format={"type": "json_object"},
        )
        raw_content = response.choices[0].message.content
        parsed = json.loads(raw_content)
        if "score" not in parsed:
            raise ValueError("Missing 'score' key in LLM JSON response")
        return {"score": int(parsed["score"])}
    except Exception as e:
        print(f"\n⚠️ OpenAI API Error: {e}")
        return {"score": 0}


# ===========================
# Main
# ===========================

def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", required=True, help="test_implicit_explanations.py output JSONL.")
    p.add_argument("--output", required=True, help="Where to write the per-step scored CSV.")
    p.add_argument("--source-csv", help="Original input CSV, only needed if --results lacks input_text.")
    p.add_argument("--id-column", default="id")
    p.add_argument("--text-column", default="text")
    p.add_argument("--summary-output", help="Defaults to <output>.step_summary.csv")
    args = p.parse_args()

    source_text_map = None
    if args.source_csv:
        source_text_map = _load_source_text_map(args.source_csv, args.id_column, args.text_column)

    step_rows = load_step_rows(args.results, source_text_map)
    fieldnames = ["id", "step", "input_text", "explanation", "num_triples", "triples_used", "groundedness_score"]

    # Resume support: if the output CSV already exists (e.g. a previous run
    # hung or was killed close to the end), don't re-score -- and re-pay
    # for -- (id, step) pairs it already judged. Every already-scored pair
    # is skipped and the file is appended to, not overwritten.
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # Lookup so a legacy row missing a column (e.g. num_triples) can be
    # backfilled from the freshly-loaded results JSONL for the same (id, step).
    step_rows_lookup = {(r["id"], r["step"]): r for r in step_rows}

    already_done: set[tuple[str, int]] = set()
    write_header = True
    if out_path.exists() and out_path.stat().st_size > 0:
        with out_path.open(encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            existing_header = reader.fieldnames
            raw_rows = list(reader)

        if existing_header == fieldnames:
            # Already in the current canonical schema -- resume as-is.
            for line_no, row in enumerate(raw_rows, start=2):
                try:
                    already_done.add((row["id"], int(row["step"])))
                except (KeyError, TypeError, ValueError):
                    raise SystemExit(
                        f"'{out_path}' line {line_no} doesn't look like a valid scored row "
                        f"({row!r}) -- the file may be truncated or corrupted from an earlier "
                        "crash. Fix or remove the bad line(s) before resuming, or point --output "
                        "at a new file."
                    )
            write_header = False
        else:
            # A different schema, most likely from an older script version.
            # Rather than discard it (real, already-paid-for GPT-4o scores),
            # migrate it to the current schema: keep id/step/groundedness_score
            # as given, and recover input_text/explanation/num_triples from a
            # 'text'/'input_text' alias in the file itself, falling back to
            # this run's freshly-loaded step data for anything still missing.
            print(f"'{out_path}' has a different (older) column layout: {existing_header}")
            print("Migrating it to the current schema instead of discarding the scores already paid for...")
            migrated = []
            skipped_corrupt = 0
            for line_no, row in enumerate(raw_rows, start=2):
                try:
                    rid = row["id"]
                    step = int(row["step"])
                    score = int(row["groundedness_score"])
                except (KeyError, TypeError, ValueError):
                    # A single corrupted row (e.g. a raw comma/newline inside an
                    # old, non-CSV-escaped text field shifted its columns) must
                    # not block migrating the rest of an otherwise-good file.
                    # It's simply treated as not-yet-scored and redone below --
                    # a small re-cost for that one row, not a blocker.
                    print(f"[WARN] '{out_path}' line {line_no} doesn't look like a valid scored "
                          f"row ({row!r}) -- skipping it, it will be re-scored.")
                    skipped_corrupt += 1
                    continue
                fresh = step_rows_lookup.get((rid, step), {})
                input_text = row.get("input_text") or row.get("text") or fresh.get("input_text", "")
                explanation = row.get("explanation") or fresh.get("explanation", "")
                raw_num_triples = row.get("num_triples")
                num_triples = int(raw_num_triples) if raw_num_triples not in (None, "") else fresh.get("num_triples", 0)
                # 'triples_used' is a newer column (added after num_triples) --
                # older files (and even the previous canonical schema) won't
                # have it, so it's always backfilled from this run's fresh
                # JSONL data rather than treated as a hard requirement.
                triples_used = row.get("triples_used") or fresh.get("triples_used", "")
                migrated.append({"id": rid, "step": step, "input_text": input_text,
                                  "explanation": explanation, "num_triples": num_triples,
                                  "triples_used": triples_used, "groundedness_score": score})
                already_done.add((rid, step))

            backup_path = out_path.with_suffix(out_path.suffix + ".legacy_backup")
            out_path.replace(backup_path)
            print(f"Original file preserved unchanged at -> {backup_path}")
            with out_path.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(migrated)
            skip_note = f" ({skipped_corrupt} corrupted row(s) skipped, will be re-scored)" if skipped_corrupt else ""
            print(f"Migrated {len(migrated)} already-scored row(s) into the new schema -> {out_path}{skip_note}")
            write_header = False

        if already_done:
            print(f"Resuming: {len(already_done)} (id, step) pair(s) already scored, will be skipped.")

    todo = [row for row in step_rows if (row["id"], row["step"]) not in already_done]
    total = len(todo)
    if not todo:
        print("Nothing left to score -- every (id, step) pair is already in the output CSV.")
    else:
        print(f"Scoring {total} (row, step) pairs with gpt-4o ({len(already_done)} already done, skipped)...")

    with out_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        for i, row in enumerate(todo, start=1):
            judged = ask_llm_judge_single(row["input_text"], row["explanation"])
            row = dict(row)
            row["groundedness_score"] = judged["score"]
            writer.writerow(row)
            if i % 10 == 0 or i == total:
                f.flush()
                print(f"Progress: {i}/{total} ({100 * i / total:.1f}%)")

    print(f"\nSaved scored CSV -> {out_path}")

    summary = summarize_by_step(step_rows_with_scores := _reread_scored(out_path))
    print_step_summary(summary)
    summary_path = args.summary_output or f"{out_path}.step_summary.csv"
    save_step_summary(summary, summary_path)
    print(f"Saved step summary -> {summary_path}")

    # Also produce the ranking/example files from the same run, using the
    # exact same functions summarize_LLM_eval_output.py uses, so a later
    # standalone re-run of that script reproduces identical numbers.
    from summarize_LLM_eval_output import find_examples, save_examples, full_ranking, save_full_ranking
    per_id_rows = _group_by_id(step_rows_with_scores)
    best, worst, all_helpful = find_examples(per_id_rows)
    ranking = full_ranking(per_id_rows)
    prefix = str(out_path.with_suffix(""))
    save_examples(best, f"{prefix}_best_examples.csv")
    save_examples(worst, f"{prefix}_worst_examples.csv")
    save_examples(all_helpful, f"{prefix}_all_helpful_examples.csv")
    save_full_ranking(ranking, f"{prefix}_full_ranking.csv")
    print(f"Saved best/worst/all-helpful examples and full ranking alongside -> {prefix}_*.csv")


def _reread_scored(path: Path) -> list[dict]:
    with open(path, encoding="utf-8", newline="") as f:
        return [
            {**row, "step": int(row["step"]), "num_triples": int(row["num_triples"]),
             "groundedness_score": int(row["groundedness_score"])}
            for row in csv.DictReader(f)
        ]


def _group_by_id(step_rows: list[dict]) -> dict:
    grouped: dict[str, list[dict]] = {}
    for row in step_rows:
        grouped.setdefault(row["id"], []).append(row)
    for rid in grouped:
        grouped[rid].sort(key=lambda r: r["step"])
    return grouped


if __name__ == "__main__":
    main()
