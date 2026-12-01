"""Quick read-only report: for every (model, dataset) in data/results/, how
many rows were generated successfully vs. how many permanently failed --
no model calls, just counts files already on disk.

Counts:
  - succeeded: lines in <label>_<dataset>.jsonl (the main output)
  - failed:    lines in <label>_<dataset>.jsonl.failed.jsonl (permanently
               excluded rows -- see run_experiment.py's failed_ids())
  - total attempted = succeeded + failed
  - % success = succeeded / total attempted

Also breaks the failures down by error type (repeat-abort / empty-content /
missing-targets-field / other), since that's usually the first thing you
want to know when deciding what to try next.

Usage:
    py generation_stats.py
    py generation_stats.py --results-dir data/results
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

MODEL_LABELS = ["qwen3-8b", "gemma3-4b", "gpt-oss-20b"]


def count_lines(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(1 for line in path.read_text(encoding="utf-8").splitlines() if line.strip())


def classify_error(error: str) -> str:
    if "token repeat limit" in error or "prediction aborted" in error:
        return "repeat_abort"
    if "generated no usable text" in error or "empty response content" in error:
        return "empty_content"
    if "'targets' field" in error:
        return "missing_targets"
    return "other"


def error_breakdown(fail_path: Path) -> dict[str, int]:
    counts: dict[str, int] = {}
    if not fail_path.exists():
        return counts
    for line in fail_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError:
            continue
        kind = classify_error(str(row.get("error", "")))
        counts[kind] = counts.get(kind, 0) + 1
    return counts


def find_datasets(results_dir: Path) -> list[tuple[str, str]]:
    """Every (label, dataset_label) that has a main output file."""
    combos = []
    for path in sorted(results_dir.glob("*.jsonl")):
        name = path.name
        if name.endswith(".exploration.jsonl") or name.endswith(".failed.jsonl"):
            continue
        if "_calibration" in name or "_for_judge" in name or "_at_" in name:
            continue
        stem = path.stem
        label = next((lbl for lbl in MODEL_LABELS if stem.startswith(lbl + "_")), None)
        if label is None:
            continue
        dataset_label = stem[len(label) + 1:]
        combos.append((label, dataset_label))
    return combos


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results-dir", default="data/results")
    args = p.parse_args()

    results_dir = Path(args.results_dir)
    combos = find_datasets(results_dir)
    if not combos:
        raise SystemExit(f"No result files found in {results_dir}.")

    rows = []
    error_kinds_seen: set[str] = set()
    for label, dataset_label in combos:
        out_path = results_dir / f"{label}_{dataset_label}.jsonl"
        fail_path = out_path.with_suffix(out_path.suffix + ".failed.jsonl")
        succeeded = count_lines(out_path)
        breakdown = error_breakdown(fail_path)
        failed = sum(breakdown.values())
        total = succeeded + failed
        error_kinds_seen.update(breakdown)
        rows.append({
            "model": label, "dataset": dataset_label,
            "succeeded": succeeded, "failed": failed, "total": total,
            "pct_success": (100 * succeeded / total) if total else 0.0,
            "breakdown": breakdown,
        })

    error_kinds = sorted(error_kinds_seen)
    header = f"{'model':<14} | {'dataset':<35} | {'ok':>6} | {'failed':>6} | {'total':>6} | {'%ok':>6}"
    for k in error_kinds:
        header += f" | {k:>16}"
    print(header)
    print("-" * len(header))

    totals = {"succeeded": 0, "failed": 0}
    totals_breakdown: dict[str, int] = {}
    for r in sorted(rows, key=lambda r: (r["model"], r["dataset"])):
        line = (f"{r['model']:<14} | {r['dataset']:<35} | {r['succeeded']:>6} | {r['failed']:>6} | "
                f"{r['total']:>6} | {r['pct_success']:>5.1f}%")
        for k in error_kinds:
            line += f" | {r['breakdown'].get(k, 0):>16}"
        print(line)
        totals["succeeded"] += r["succeeded"]
        totals["failed"] += r["failed"]
        for k, v in r["breakdown"].items():
            totals_breakdown[k] = totals_breakdown.get(k, 0) + v

    grand_total = totals["succeeded"] + totals["failed"]
    print("-" * len(header))
    line = (f"{'TOTAL':<14} | {'':<35} | {totals['succeeded']:>6} | {totals['failed']:>6} | "
            f"{grand_total:>6} | {(100 * totals['succeeded'] / grand_total if grand_total else 0):>5.1f}%")
    for k in error_kinds:
        line += f" | {totals_breakdown.get(k, 0):>16}"
    print(line)


if __name__ == "__main__":
    main()
