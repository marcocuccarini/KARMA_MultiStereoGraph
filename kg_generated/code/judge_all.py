"""Run LLM_evaluation.py (GPT-4o judge) over every raw results file produced
by run_experiment.py, then merge every per-file ranking into one combined,
cross-model/cross-dataset leaderboard.

Judges ALL steps recorded for every row (the graph-free draft and however
deep KG retrieval actually went, per run_experiment.py's --always-retrieve
default) -- so the "before/after" delta reflects the maximum depth reached,
not any particular confidence threshold. Use select_by_threshold.py first if
you want to judge a specific threshold's decisions instead.

Resumable: LLM_evaluation.py itself skips (id, step) pairs already scored in
an existing output CSV, so re-running this after an interruption only pays
for what's missing.

Requires the OpenAI API key to already be set inside LLM_evaluation.py (per
that file's own instructions) -- this script never asks for or transmits it.

Usage:
    py judge_all.py
    py judge_all.py --results-dir data/results
"""
from __future__ import annotations

import argparse
import csv
import re
import subprocess
import sys
from pathlib import Path

# Must match run_experiment.py's MODELS labels, used to correctly split
# "<label>_<dataset>.jsonl" filenames (dataset names can contain underscores,
# so a naive split on the first "_" is not safe).
MODEL_LABELS = ["qwen3-8b", "gemma3-4b", "gpt-oss-20b"]


def find_raw_result_files(results_dir: Path) -> list[tuple[str, str, Path]]:
    """Return (label, dataset_label, path) for every raw generation file,
    excluding calibration/exploration/threshold-resolved/already-judged
    files that also live in this directory."""
    found = []
    for path in sorted(results_dir.glob("*.jsonl")):
        name = path.name
        if name.endswith(".exploration.jsonl"):
            continue
        if "_calibration" in name or "_for_judge" in name or "_at_" in name:
            continue
        stem = path.stem  # strips one ".jsonl"
        label = next((lbl for lbl in MODEL_LABELS if stem.startswith(lbl + "_")), None)
        if label is None:
            print(f"[WARN] Skipping {name}: doesn't start with a known model label {MODEL_LABELS}.")
            continue
        dataset_label = stem[len(label) + 1:]
        found.append((label, dataset_label, path))
    return found


def run_judge(python_exe: str, results_path: Path, output_path: Path) -> bool:
    cmd = [python_exe, "LLM_evaluation.py", "--results", str(results_path), "--output", str(output_path)]
    print(f"  -> {' '.join(cmd)}")
    result = subprocess.run(cmd)
    return result.returncode == 0


def merge_rankings(results_dir: Path, combos: list[tuple[str, str, Path]]) -> None:
    all_rows = []
    fieldnames = None
    for label, dataset_label, results_path in combos:
        prefix = results_dir / f"{label}_{dataset_label}_LLM_eval"
        ranking_path = Path(f"{prefix}_full_ranking.csv")
        if not ranking_path.exists():
            print(f"[WARN] No ranking file at {ranking_path}, skipping it in the combined leaderboard.")
            continue
        with ranking_path.open(encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            if fieldnames is None:
                fieldnames = reader.fieldnames
            for row in reader:
                row["model"] = label
                row["dataset"] = dataset_label
                all_rows.append(row)

    if not all_rows:
        print("\n[WARN] No per-file rankings found -- nothing to combine.")
        return

    def sort_key(row: dict):
        try:
            delta = int(row["delta"])
        except (KeyError, ValueError):
            delta = 0
        try:
            after_score = int(row["after_score"])
        except (KeyError, ValueError):
            after_score = 0
        return (delta, after_score, row.get("model", ""), row.get("dataset", ""), row.get("id", ""))

    all_rows.sort(key=sort_key)
    for rank, row in enumerate(all_rows, start=1):
        row["global_rank"] = rank

    combined_path = results_dir / "ALL_full_ranking.csv"
    out_fieldnames = ["global_rank", "model", "dataset"] + [f for f in (fieldnames or []) if f != "rank"]
    with combined_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=out_fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(all_rows)
    print(f"\nCombined leaderboard across {len(combos)} (model, dataset) file(s), "
          f"{len(all_rows)} example(s) total -> {combined_path}")
    print("  (sorted worst-to-best by delta, same convention as each file's own _full_ranking.csv)")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results-dir", default="data/results")
    p.add_argument("--python-exe", default=sys.executable)
    args = p.parse_args()

    results_dir = Path(args.results_dir)
    combos = find_raw_result_files(results_dir)
    if not combos:
        sys.exit(f"No raw result files found in {results_dir} -- run run_experiment.py first.")

    print(f"Found {len(combos)} raw result file(s) to judge:")
    for label, dataset_label, path in combos:
        print(f"  {label} x {dataset_label} -> {path}")

    failures = []
    for label, dataset_label, results_path in combos:
        output_path = results_dir / f"{label}_{dataset_label}_LLM_eval.csv"
        print(f"\n=== Judging {label} x {dataset_label} ===")
        ok = run_judge(args.python_exe, results_path, output_path)
        if not ok:
            print(f"  [ERROR] LLM_evaluation.py failed for {label} x {dataset_label} -- "
                  "moving on, re-run this script later to retry just this one.")
            failures.append((label, dataset_label))

    merge_rankings(results_dir, combos)

    if failures:
        print(f"\n{len(failures)} combination(s) failed:")
        for label, dataset_label in failures:
            print(f"  - {label} x {dataset_label}")
        print("Re-running this script will retry only what's missing (resume by id/step), not from zero.")
    else:
        print("\nAll combinations judged successfully.")


if __name__ == "__main__":
    main()
