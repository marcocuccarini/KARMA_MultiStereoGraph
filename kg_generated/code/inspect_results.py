"""Pretty-print the process (every candidate triple considered, its 0-5
score, whether it was selected, the accept/reject reasoning) and the final
extracted triples, for rows already produced by test_implicit_explanations.py.

No re-run needed and no extra API/model calls: test_implicit_explanations.py
already writes two files for every run, even in --quiet mode (the mode
run_all_experiments.py uses for the bulk multi-model run):
  - <output>.jsonl                    -- per-row final steps + retrieved triples
  - <output>.jsonl.exploration.jsonl  -- the full candidate-triple trace (every
                                          candidate considered, its score, and
                                          why each elaboration was accepted or
                                          rejected)
This script just reads both and renders them the same way
test_implicit_explanations.py's own live transcript does.

Usage:
    py inspect_results.py --output data/results/qwen3-8b_test_SBIC_combned_filtered.jsonl
    py inspect_results.py --output <...>.jsonl --id abc123
    py inspect_results.py --output <...>.jsonl --limit 5
"""
import argparse
import json
from pathlib import Path


def _fmt_triple(triple) -> str:
    return f"({triple[0]}) --[{triple[1]}]--> ({triple[2]})"


def load_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    if not path.exists():
        return rows
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                rows.append(json.loads(line))
            except ValueError:
                pass
    return rows


def _fmt(value) -> str:
    return f"{value:.3f}" if isinstance(value, (int, float)) else "?"


def print_row(row_no: int, main_row: dict, trace_row: dict | None) -> None:
    rid = main_row.get("id")
    print(f"\n{'#' * 78}\nROW {row_no}  id={rid}\n{'#' * 78}")
    if "input_text" in main_row:
        print(f"INPUT TEXT: {main_row['input_text']}")

    steps = main_row.get("steps", [])
    if steps:
        draft = steps[0]
        print(f"STEP 0 (graph-free draft)  confidence={_fmt(draft.get('confidence'))}  "
              f"normalized_entropy={_fmt(draft.get('normalized_entropy'))}")
        print(f"  targets: {draft.get('targets')}")
        print(f"  explanation: {draft.get('explanation')}")

    exploration = (trace_row or {}).get("exploration", [])
    for round_trace in exploration:
        d = round_trace.get("depth")
        print(f"\n  {'-' * 74}\n  STEP {d} -- {round_trace.get('mode')}")
        if round_trace.get("targets"):
            print(f"    retrieval targets: {round_trace['targets']}")
        print(f"    explanation before this step: {round_trace.get('explanation_before_step')}")
        candidates = round_trace.get("candidate_triples", [])
        scores = round_trace.get("candidate_scores", [])
        selected = round_trace.get("selected_triples", [])
        print(f"    candidate triples ({len(candidates)}):")
        if not candidates:
            print("      (none)")
        for index, triple in enumerate(candidates):
            score = scores[index] if index < len(scores) else None
            score_str = f"score={score}/5" if score is not None else "score=?"
            marker = "  <-- SELECTED" if triple in selected else ""
            print(f"      [{index}] {_fmt_triple(triple)}  {score_str}{marker}")
        accepted = round_trace.get("accepted")
        pattern_name = round_trace.get("pattern_named")
        if pattern_name:
            print(f"    pattern named: {pattern_name!r} (licensed by fact "
                  f"{round_trace.get('pattern_supporting_fact')})")
        elif round_trace.get("pattern_naming_note"):
            print(f"    pattern naming: {round_trace['pattern_naming_note']}")
        if accepted is None:
            print("    (no candidates cleared the usefulness threshold -- refinement not attempted)")
        else:
            verdict = "ACCEPTED" if accepted else "REJECTED (kept prior explanation)"
            print(f"    elaboration verdict: {verdict}")
            print(f"    reason: {round_trace.get('accept_reject_reason', '')}")
            if not accepted and pattern_name:
                print("    (pattern name above was still kept -- only the further elaboration was rejected)")
        print(f"    explanation after this step: {round_trace.get('explanation_after_step')}")

    if not exploration and trace_row is None:
        print("\n  (no exploration trace available for this row -- see the [WARN] above)")

    final_step = steps[-1] if steps else {}
    final_triples = final_step.get("retrieved_triples", [])
    print(f"\n  {'=' * 74}")
    print(f"  FINAL EXPLANATION (depth reached {main_row.get('depth_reached')}): {final_step.get('explanation')}")
    print(f"  FINAL CONFIDENCE: {_fmt(final_step.get('confidence'))}   "
          f"NORMALIZED ENTROPY: {_fmt(final_step.get('normalized_entropy'))}")
    print(f"  FINAL TRIPLES USED ({len(final_triples)}):")
    if not final_triples:
        print("    (none -- explanation is the graph-free draft)")
    for triple in final_triples:
        print(f"    {_fmt_triple(triple)}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--output", required=True,
                   help="the main results .jsonl, e.g. data/results/qwen3-8b_test_SBIC_combned_filtered.jsonl")
    p.add_argument("--exploration-log",
                   help="defaults to <output>.exploration.jsonl (written automatically by "
                        "test_implicit_explanations.py alongside --output)")
    p.add_argument("--id", help="only show the row with this id")
    p.add_argument("--limit", type=int, help="only show the first N (matching) rows")
    args = p.parse_args()

    out_path = Path(args.output)
    trace_path = Path(args.exploration_log) if args.exploration_log else Path(str(out_path) + ".exploration.jsonl")

    main_rows = load_jsonl(out_path)
    if not main_rows:
        raise SystemExit(f"No rows found in {out_path} (file missing or empty).")
    trace_rows = load_jsonl(trace_path)
    trace_by_id = {r.get("id"): r for r in trace_rows}
    if not trace_rows:
        print(f"[WARN] No exploration trace found at {trace_path} -- only the step summaries "
              "(final explanation/triples per step) will be shown below, not the "
              "candidate-by-candidate process. Check the path if you expected one.\n")

    shown = 0
    for row_no, main_row in enumerate(main_rows, start=1):
        rid = main_row.get("id")
        if args.id is not None and str(rid) != str(args.id):
            continue
        print_row(row_no, main_row, trace_by_id.get(rid))
        shown += 1
        if args.limit is not None and shown >= args.limit:
            break
    if shown == 0:
        print("No matching rows found.")


if __name__ == "__main__":
    main()
