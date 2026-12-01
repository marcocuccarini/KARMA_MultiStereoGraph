"""Recompute LLM-judge statistics from an already-scored CSV -- no new
OpenAI calls, so this is free and instant to re-run.

Reuses the exact same step-summary functions as LLM_evaluation.py (imported,
not reimplemented) so the numbers are guaranteed identical to what the judge
run itself printed.

On top of the per-step summary, this produces four example files:
  - <prefix>_best_examples.csv         top-N rows by improvement (delta)
  - <prefix>_worst_examples.csv        top-N rows by regression (delta)
  - <prefix>_all_helpful_examples.csv  EVERY row where the KG genuinely
                                        helped (delta > 0 and triples were
                                        actually used) -- no top-N cap
  - <prefix>_full_ranking.csv          EVERY example (id), one row each,
                                        ranked WORST-to-BEST by delta (biggest
                                        regression first, biggest improvement
                                        last) -- the complete leaderboard,
                                        including unchanged/never-triggered
                                        rows, not just the helpful ones

Usage:
    python summarize_LLM_eval_output.py --scored-csv data/implicit_test_results_LLM_eval.csv \
        --output-prefix data/implicit_test_results
"""
import argparse
import csv
from pathlib import Path

from llm_eval_shared import print_step_summary, save_step_summary, summarize_by_step


def load_step_rows_from_csv(scored_csv: str) -> list[dict]:
    """Read a CSV produced by LLM_evaluation.py (id, step, input_text,
    explanation, num_triples, triples_used, groundedness_score). Tolerates
    legacy files missing num_triples/triples_used (defaults to 0/"", with a
    warning)."""
    rows = []
    with open(scored_csv, encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        has_num_triples = reader.fieldnames is not None and "num_triples" in reader.fieldnames
        has_triples_used = reader.fieldnames is not None and "triples_used" in reader.fieldnames
        if not has_num_triples:
            print("[WARN] 'num_triples' column missing from scored CSV (legacy file?) -- defaulting to 0.")
        if not has_triples_used:
            print("[WARN] 'triples_used' column missing from scored CSV (older file?) -- the actual facts "
                  "won't be shown, only counts. Re-run LLM_evaluation.py once (no new API calls needed for "
                  "already-scored rows) to backfill it from the results JSONL.")
        for row in reader:
            rows.append({
                "id": row.get("id", ""),
                "step": int(row["step"]),
                "input_text": row.get("input_text", ""),
                "explanation": row.get("explanation", ""),
                "num_triples": int(row["num_triples"]) if has_num_triples and row.get("num_triples") not in (None, "") else 0,
                "triples_used": row.get("triples_used", "") if has_triples_used else "",
                "groundedness_score": int(row["groundedness_score"]),
            })
    return rows


def _group_by_id(step_rows: list[dict]) -> dict:
    grouped: dict[str, list[dict]] = {}
    for row in step_rows:
        grouped.setdefault(row["id"], []).append(row)
    for rid in grouped:
        grouped[rid].sort(key=lambda r: r["step"])
    return grouped


def _example_record(rid: str, rows: list[dict]) -> dict:
    """Build one summary record for an example (all its steps -> one row).

    'num_triples' is the total count across every step (how much retrieval
    happened at all); 'triples_used' is the actual facts from the FINAL
    step -- the ones that produced the explanation you'd actually read.
    """
    first, last = rows[0], rows[-1]
    total_num_triples = sum(r["num_triples"] for r in rows)
    return {
        "id": rid,
        "text": first["input_text"],
        "before_explanation": first["explanation"],
        "after_explanation": last["explanation"],
        "before_score": first["groundedness_score"],
        "after_score": last["groundedness_score"],
        "final_step": last["step"],
        "num_triples": total_num_triples,
        "triples_used": last.get("triples_used", ""),
        "delta": last["groundedness_score"] - first["groundedness_score"],
    }


def find_examples(step_rows_by_id: dict, top_n: int = 20) -> tuple[list[dict], list[dict], list[dict]]:
    """Return (best, worst, all_helpful).

    best/worst: top-N by delta among examples that actually reached more
    than one step (delta is meaningless for a row the KG never touched).
    all_helpful: EVERY row where delta > 0 AND triples were used -- no cap.
    """
    multi_step = [_example_record(rid, rows) for rid, rows in step_rows_by_id.items() if len(rows) > 1]
    ranked_desc = sorted(multi_step, key=lambda r: r["delta"], reverse=True)
    ranked_asc = sorted(multi_step, key=lambda r: r["delta"])
    best = ranked_desc[:top_n]
    worst = ranked_asc[:top_n]
    all_helpful = [r for r in ranked_desc if r["delta"] > 0 and r["num_triples"] > 0]
    return best, worst, all_helpful


def full_ranking(step_rows_by_id: dict) -> list[dict]:
    """The complete leaderboard: EVERY example, one row each, WORST delta
    (biggest regression) first and BEST delta (biggest improvement) last --
    including examples where the KG never triggered (single step, delta ==
    0) and examples that regressed.

    Ties broken by after_score (lower first, consistent with worst-to-best),
    then by id for stability.
    """
    records = [_example_record(rid, rows) for rid, rows in step_rows_by_id.items()]
    records.sort(key=lambda r: (r["delta"], r["after_score"], r["id"]))
    for rank, record in enumerate(records, start=1):
        record["rank"] = rank
    return records


def print_examples(title: str, examples: list[dict]) -> None:
    print(f"\n=== {title} ({len(examples)}) ===")
    for ex in examples:
        print(f"  id={ex['id']}  delta={ex['delta']:+d}  ({ex['before_score']} -> {ex['after_score']})  "
              f"final_step={ex['final_step']}  triples={ex['num_triples']}")
        print(f"    text: {ex['text']}")
        print(f"    before: {ex['before_explanation']}")
        print(f"    after:  {ex['after_explanation']}")
        if ex.get("triples_used"):
            print(f"    facts used (final step): {ex['triples_used']}")


def save_examples(examples: list[dict], path: str) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        fieldnames = ["id", "text", "before_explanation", "after_explanation",
                      "before_score", "after_score", "final_step", "num_triples",
                      "triples_used", "delta"]
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for ex in examples:
            writer.writerow(ex)


def save_full_ranking(ranking: list[dict], path: str) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        fieldnames = ["rank", "id", "text", "before_explanation", "after_explanation",
                      "before_score", "after_score", "final_step", "num_triples",
                      "triples_used", "delta"]
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for record in ranking:
            writer.writerow(record)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--scored-csv", required=True, help="CSV produced by LLM_evaluation.py.")
    p.add_argument("--output-prefix", required=True, help="Prefix for all output files (summary, examples, ranking).")
    p.add_argument("--top-n", type=int, default=20, help="How many rows in the best/worst example files (full ranking is uncapped).")
    args = p.parse_args()

    step_rows = load_step_rows_from_csv(args.scored_csv)
    summary = summarize_by_step(step_rows)
    print_step_summary(summary)
    summary_path = f"{args.output_prefix}_step_summary.csv"
    save_step_summary(summary, summary_path)
    print(f"\nSaved step summary -> {summary_path}")

    by_id = _group_by_id(step_rows)
    best, worst, all_helpful = find_examples(by_id, top_n=args.top_n)
    ranking = full_ranking(by_id)

    print_examples(f"TOP {args.top_n} BEST (KG helped most)", best)
    print_examples(f"TOP {args.top_n} WORST (KG hurt most / regressed)", worst)

    best_path = f"{args.output_prefix}_best_examples.csv"
    worst_path = f"{args.output_prefix}_worst_examples.csv"
    helpful_path = f"{args.output_prefix}_all_helpful_examples.csv"
    ranking_path = f"{args.output_prefix}_full_ranking.csv"
    save_examples(best, best_path)
    save_examples(worst, worst_path)
    save_examples(all_helpful, helpful_path)
    save_full_ranking(ranking, ranking_path)

    print(f"\nSaved best examples        -> {best_path}")
    print(f"Saved worst examples       -> {worst_path}")
    print(f"Saved all helpful examples -> {helpful_path}  ({len(all_helpful)} rows, no cap)")
    print(f"Saved FULL ranking         -> {ranking_path}  ({len(ranking)} rows, every example, best to worst)")


if __name__ == "__main__":
    main()
