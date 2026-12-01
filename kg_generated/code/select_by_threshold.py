"""Given results produced with --always-retrieve (run_experiment.py's default,
which records the graph-free draft AND every KG-retrieval step reached, for
EVERY row, regardless of confidence), replay any --confidence-threshold you
want and see exactly which step's explanation would have been used for each
row -- with no model calls, no recomputation, in a fraction of a second.

This mirrors EntropyGuidedExplainer.explain()'s own decision rule exactly:
walk the steps in order (step 0 = graph-free draft, step 1, step 2, ...) and
stop at the FIRST step whose confidence >= threshold. If no step reaches the
threshold even at the deepest one reached, that deepest step is used (same
as the real pipeline: it keeps refining until confidence clears the bar or
--max-depth runs out, whichever comes first).

Usage:
    py select_by_threshold.py --results data/results/qwen3-8b_test_SBIC_combned_filtered.jsonl --confidence-threshold 0.7
    py select_by_threshold.py --results <...>.jsonl --scan 0.5 0.6 0.7 0.8 0.9
    py select_by_threshold.py --results <...>.jsonl --confidence-threshold 0.7 --output data/results/qwen3-8b_test_SBIC_combned_filtered_at_0.7.jsonl
"""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path


def load_rows(path: Path) -> list[dict]:
    rows = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except ValueError:
            print(f"[WARN] Skipping line {line_no}: not valid JSON.")
    return rows


def select_step(steps: list[dict], threshold: float) -> dict:
    """Replay explain()'s own stopping rule: the first step whose confidence
    clears the threshold wins; otherwise the deepest step reached does."""
    for step in steps:
        if step.get("confidence", 0.0) >= threshold:
            return step
    return steps[-1]


def summarize(row: dict, threshold: float) -> dict:
    steps = row.get("steps") or []
    chosen = select_step(steps, threshold)
    return {
        "id": row.get("id"),
        "chosen_depth": chosen.get("depth"),
        "max_depth_reached": row.get("depth_reached"),
        "used_retrieval": chosen.get("depth", 0) > 0,
        "chosen_confidence": chosen.get("confidence"),
        "draft_confidence": steps[0].get("confidence") if steps else None,
        "num_triples": len(chosen.get("retrieved_triples") or []),
        "explanation": chosen.get("explanation"),
    }


def report_for_threshold(rows: list[dict], threshold: float) -> list[dict]:
    summaries = [summarize(r, threshold) for r in rows if r.get("steps")]
    n = len(summaries)
    used = sum(1 for s in summaries if s["used_retrieval"])
    print(f"\n=== threshold {threshold:.4f} ===")
    print(f"  {n} row(s) -- {used} ({used / n * 100:.1f}%) would use at least one KG retrieval step, "
          f"{n - used} ({(n - used) / n * 100:.1f}%) would keep the graph-free draft.")
    if n:
        depths = [s["chosen_depth"] for s in summaries]
        print(f"  mean chosen depth: {statistics.mean(depths):.2f}")
    return summaries


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", required=True,
                   help="A results .jsonl from run_experiment.py (ideally run with --always-retrieve, "
                        "the default, so every row has both the draft and the deepest retrieval step).")
    p.add_argument("--confidence-threshold", type=float,
                   help="Replay this single threshold and print/save the resulting selection.")
    p.add_argument("--scan", type=float, nargs="+",
                   help="Instead of one threshold, report the retrieval-usage rate for each of these "
                        "(e.g. --scan 0.5 0.6 0.7 0.8 0.9), so you can see the tradeoff before picking one.")
    p.add_argument("--output", help="Optional: save the per-row selection (one JSON object per line) here. "
                                     "Only used with --confidence-threshold (not --scan).")
    args = p.parse_args()
    if not args.confidence_threshold and not args.scan:
        p.error("Pass either --confidence-threshold (one value) or --scan (several, to compare).")

    rows = load_rows(Path(args.results))
    if not rows:
        p.error(f"No usable rows found in {args.results}.")

    if args.scan:
        for t in args.scan:
            report_for_threshold(rows, t)
        return

    summaries = report_for_threshold(rows, args.confidence_threshold)
    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as f:
            for s in summaries:
                f.write(json.dumps(s, ensure_ascii=False) + "\n")
        print(f"\nSaved {len(summaries)} row selection(s) -> {out_path}")


if __name__ == "__main__":
    main()
