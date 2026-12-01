"""Re-attempt ONLY the rows that permanently failed in a previous
run_experiment.py run (recorded in each <output>.jsonl.failed.jsonl sidecar),
using whatever retry logic run_experiment.py/explainer.py currently have
(e.g. the 5-attempt, temperature+prompt-varied retry in _initial()).

Why this is needed instead of just re-running run_experiment.py: once a row
is written to .failed.jsonl, run_experiment.py's main loop excludes it from
all future rounds FOREVER (on purpose -- see failed_ids() in run_experiment.py --
this is what stops a permanently-broken row from being retried every round
and stalling the whole dataset). So a stronger retry policy added LATER
(like the 5-attempt one) never gets a chance to run on rows that already
failed under an OLDER, weaker policy, unless something explicitly gives them
another shot. That's what this script does.

For each id it retries:
  - SUCCESS -> appended to the main <output>.jsonl (and its .exploration.jsonl
    trace), exactly like a normal successful row, and removed from
    .failed.jsonl.
  - STILL FAILS -> stays in .failed.jsonl (with the new error message), so a
    future retry_failed.py run (e.g. after raising --max-initial-attempts
    further) can try it again.

Usage:
    py retry_failed.py
    py retry_failed.py --results-dir data/results
    py retry_failed.py --max-initial-attempts 20   # give it an even longer leash this time
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from run_experiment import (
    FixedOllamaClient,
    MODELS,
    existing_ids,
)
from implicit_explanation.retrieval import ConceptGraph, BertBaseRetriever
from implicit_explanation.explainer import EntropyGuidedExplainer

MODEL_BY_LABEL = dict(MODELS)


def find_failed_files(results_dir: Path) -> list[tuple[str, str, Path]]:
    """Return (label, dataset_label, fail_path) for every non-empty
    <label>_<dataset>.jsonl.failed.jsonl sidecar."""
    found = []
    for fail_path in sorted(results_dir.glob("*.jsonl.failed.jsonl")):
        if fail_path.stat().st_size == 0:
            continue
        # "<label>_<dataset>.jsonl.failed.jsonl" -> strip the trailing
        # ".jsonl.failed.jsonl" to recover "<label>_<dataset>".
        stem = fail_path.name[: -len(".jsonl.failed.jsonl")]
        label = next((lbl for lbl in MODEL_BY_LABEL if stem.startswith(lbl + "_")), None)
        if label is None:
            print(f"[WARN] Skipping {fail_path.name}: doesn't start with a known model label {list(MODEL_BY_LABEL)}.")
            continue
        dataset_label = stem[len(label) + 1:]
        found.append((label, dataset_label, fail_path))
    return found


def load_failed_rows(fail_path: Path) -> dict[str, dict]:
    """id -> {"input_text":..., "error":...}, deduped (a row may appear more
    than once if it failed across several rounds before the exclusion fix)."""
    rows: dict[str, dict] = {}
    for line_no, line in enumerate(fail_path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            rows[str(row["id"])] = {"input_text": row.get("input_text", ""), "error": row.get("error", "")}
        except (ValueError, KeyError):
            print(f"[WARN] {fail_path.name} line {line_no}: not a valid failed-row record, skipping.")
    return rows


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results-dir", default="data/results")
    p.add_argument("--graph", default="data/concept_kg_general.json")
    p.add_argument("--bert-model", default="bert-base-multilingual-cased")
    p.add_argument("--max-depth", type=int, default=2)
    p.add_argument("--max-initial-attempts", type=int, default=5,
                    help="Same meaning as run_experiment.py's flag of the same name -- how many "
                         "varied-prompt/temperature attempts _initial() gets per row THIS time.")
    p.add_argument("--confidence-threshold", type=float, default=None,
                    help="Same meaning as run_experiment.py's flag of the same name (default: the "
                         "always-retrieve sentinel 1.01).")
    p.add_argument("--max-new-tokens", type=int, default=900)
    args = p.parse_args()

    results_dir = Path(args.results_dir)
    combos = find_failed_files(results_dir)
    if not combos:
        sys.exit(f"No non-empty *.jsonl.failed.jsonl files found in {results_dir} -- nothing to retry.")

    print(f"Found {len(combos)} (model, dataset) combination(s) with failed rows to retry:")
    for label, dataset_label, fail_path in combos:
        rows = load_failed_rows(fail_path)
        print(f"  {label} x {dataset_label}: {len(rows)} failed row(s)")

    print("\nLoading knowledge graph and retriever (once for this whole run)...")
    graph = ConceptGraph(args.graph)
    retriever = BertBaseRetriever(graph, args.bert_model)
    print(f"Loaded {len(graph.triples):,} triples and {len(graph.nodes):,} concepts.")

    threshold = args.confidence_threshold if args.confidence_threshold is not None else 1.01

    # One client/explainer per model label, reused across all of that
    # model's datasets, same as run_experiment.py does.
    explainer_by_label: dict[str, EntropyGuidedExplainer] = {}

    total_recovered = 0
    total_still_failed = 0

    for label, dataset_label, fail_path in combos:
        model_id = MODEL_BY_LABEL.get(label)
        if model_id is None:
            print(f"[WARN] Unknown model label '{label}', skipping {fail_path.name}.")
            continue
        if label not in explainer_by_label:
            client = FixedOllamaClient(model_id, max_new_tokens=args.max_new_tokens)
            explainer_by_label[label] = EntropyGuidedExplainer(
                client, retriever, threshold, 8, max_depth=args.max_depth,
                max_initial_attempts=args.max_initial_attempts,
            )
        explainer = explainer_by_label[label]

        out_path = results_dir / f"{label}_{dataset_label}.jsonl"
        trace_path = out_path.with_suffix(out_path.suffix + ".exploration.jsonl")
        failed_rows = load_failed_rows(fail_path)
        already_done = existing_ids(out_path)
        # A row could already be in the main output from an earlier partial
        # retry run -- don't redo it, just drop it from the failed set.
        failed_rows = {rid: v for rid, v in failed_rows.items() if rid not in already_done}

        print(f"\n=== Retrying {label} x {dataset_label}: {len(failed_rows)} row(s) "
              f"(up to {args.max_initial_attempts} attempts each) ===")
        still_failing: dict[str, dict] = {}
        recovered = 0
        with out_path.open("a", encoding="utf-8") as f, trace_path.open("a", encoding="utf-8") as trace_f:
            for rid, info in failed_rows.items():
                text = info["input_text"]
                try:
                    result = explainer.explain(text)
                except Exception as exc:
                    new_error = f"{type(exc).__name__}: {exc}"
                    print(f"    [STILL FAILING] id={rid}: {new_error}")
                    still_failing[rid] = {"input_text": text, "error": new_error}
                    continue
                item = {
                    "id": rid,
                    "steps": [dict(s) for s in result.steps],
                    "depth_reached": result.depth_reached,
                    "input_text": text,
                }
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
                f.flush()
                trace = {
                    "id": rid,
                    "implicit_explanation": result.explanation,
                    "targets": result.targets,
                    "confidence": result.confidence,
                    "normalized_entropy": result.normalized_entropy,
                    "depth_reached": result.depth_reached,
                    "exploration": result.exploration,
                }
                trace_f.write(json.dumps(trace, ensure_ascii=False) + "\n")
                trace_f.flush()
                recovered += 1
                print(f"    [RECOVERED] id={rid}: confidence={result.confidence:.3f} depth={result.depth_reached}")

        # Rewrite the failed sidecar with only the rows still failing (or
        # remove it entirely once nothing is left -- an empty sidecar would
        # otherwise keep showing up in find_failed_files on a later run).
        if still_failing:
            with fail_path.open("w", encoding="utf-8") as f:
                for rid, info in still_failing.items():
                    f.write(json.dumps({"id": rid, "error": info["error"], "input_text": info["input_text"]},
                                        ensure_ascii=False) + "\n")
        else:
            fail_path.unlink(missing_ok=True)

        print(f"  {label} x {dataset_label}: recovered {recovered}/{len(failed_rows)}, "
              f"{len(still_failing)} still failing.")
        total_recovered += recovered
        total_still_failed += len(still_failing)

    print(f"\n=== TOTAL: recovered {total_recovered}, still failing {total_still_failed} ===")


if __name__ == "__main__":
    main()
