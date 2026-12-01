"""Compare, using ALREADY-computed LLM-judge scores (no new OpenAI calls),
what different decision strategies for "how deep to trust KG retrieval"
would actually score -- so you can pick a --confidence-threshold for real
use with evidence, instead of guessing.

Joins two files you already have per (model, dataset):
  - data/results/<label>_<dataset>.jsonl           (run_experiment.py's raw
    output: per row, every step's CONFIDENCE, from the entropy-guided
    explainer -- this is what a real, deployable threshold rule can see)
  - data/results/<label>_<dataset>_LLM_eval.csv     (LLM_evaluation.py's
    per-step groundedness_score, 0-3, from GPT-4o -- this is "ground truth"
    quality, but NOT something a live threshold rule has access to)

For each strategy below, reports: n examples, mean score before (step 0,
the graph-free draft) vs after (the step the strategy selects), mean delta,
and the % of rows that improved / regressed / stayed the same.

Strategies compared:
  - draft_only           baseline: always keep step 0 (never use the KG)
  - deepest              baseline: always keep the deepest step reached
                         (today's default behavior with --always-retrieve)
  - threshold @ T        for each T in --scan: replay the SAME stopping
                         rule EntropyGuidedExplainer.explain() uses (first
                         step whose CONFIDENCE >= T, else deepest) -- this
                         is deployable: it only looks at confidence.
  - incremental          walks depth 0, 1, 2, ...; keeps going deeper only
                         while the JUDGE score keeps increasing, stops (and
                         reverts to the last good step) the moment a deeper
                         step's score is not higher. NOT deployable on its
                         own (it needs the judge score to decide), but shows
                         what a "stop as soon as it stops helping" policy
                         would achieve if you had a perfect judge.
  - oracle_best          the best-scoring step at ANY depth reached, even if
                         reached only after a dip. This is the theoretical
                         CEILING -- no confidence-based rule can beat it,
                         only get closer to it.

Comparing threshold @ T's numbers against incremental/oracle_best tells you
how much quality you're leaving on the table by using confidence (cheap,
deployable) instead of the judge itself (expensive, offline-only).

On top of the strategy comparison, ALSO reports a "score by depth level"
table: the mean judge score pooled over every row that reached depth 0, 1,
2, ... -- independent of any selection strategy -- so you can see directly
whether going deeper tends to help, hurt, or plateau, at each depth.

One run prints everything by default: OVERALL (all models/datasets pooled),
then a breakdown per MODEL, per DATASET, and per (MODEL, DATASET) combo --
each with both tables. Two CSVs are saved automatically.

Usage:
    py analyze_thresholds.py
    py analyze_thresholds.py --results-dir data/results --scan 0.5 0.6 0.7 0.75 0.8 0.85 0.9
    py analyze_thresholds.py --no-by-model --no-by-dataset --no-by-model-dataset  # overall only
    py analyze_thresholds.py --output data/results/threshold_analysis.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path

MODEL_LABELS = ["qwen3-8b", "gemma3-4b", "gpt-oss-20b"]

DEFAULT_SCAN = [0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95]


def find_combos(results_dir: Path) -> list[tuple[str, str, Path, Path]]:
    """Return (label, dataset_label, raw_path, scored_csv_path) for every
    (model, dataset) that has BOTH a raw results file and a judged CSV."""
    combos = []
    for raw_path in sorted(results_dir.glob("*.jsonl")):
        name = raw_path.name
        if name.endswith(".exploration.jsonl") or name.endswith(".failed.jsonl"):
            continue
        if "_calibration" in name or "_for_judge" in name or "_at_" in name:
            continue
        stem = raw_path.stem
        label = next((lbl for lbl in MODEL_LABELS if stem.startswith(lbl + "_")), None)
        if label is None:
            continue
        dataset_label = stem[len(label) + 1:]
        scored_csv = results_dir / f"{label}_{dataset_label}_LLM_eval.csv"
        if not scored_csv.exists():
            print(f"[WARN] No judged CSV for {label} x {dataset_label} (expected {scored_csv.name}) -- skipping.")
            continue
        combos.append((label, dataset_label, raw_path, scored_csv))
    return combos


def load_confidence_steps(raw_path: Path) -> dict[str, list[dict]]:
    """id -> [{"depth": int, "confidence": float}, ...] sorted by depth."""
    out: dict[str, list[dict]] = {}
    for line_no, line in enumerate(raw_path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError:
            print(f"[WARN] {raw_path.name} line {line_no}: not valid JSON, skipping.")
            continue
        steps = row.get("steps") or []
        out[str(row.get("id"))] = sorted(
            [{"depth": s.get("depth", 0), "confidence": s.get("confidence", 0.0)} for s in steps],
            key=lambda s: s["depth"],
        )
    return out


def load_scores(scored_csv: Path) -> dict[str, dict[int, int]]:
    """id -> {depth: groundedness_score}."""
    out: dict[str, dict[int, int]] = {}
    with scored_csv.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            rid = row.get("id", "")
            try:
                depth = int(row["step"])
                score = int(row["groundedness_score"])
            except (KeyError, ValueError):
                continue
            out.setdefault(rid, {})[depth] = score
    return out


def select_by_confidence(steps: list[dict], threshold: float) -> int:
    """Same stopping rule EntropyGuidedExplainer.explain() uses: first depth
    whose confidence >= threshold, else the deepest depth reached."""
    for s in steps:
        if s["confidence"] >= threshold:
            return s["depth"]
    return steps[-1]["depth"] if steps else 0


def select_incremental(depths_scores: list[tuple[int, int]]) -> int:
    """Walk depths in order; keep going deeper only while the score keeps
    increasing. Stops (reverts to the last accepted depth) the moment a
    deeper step does not improve on it."""
    best_depth, best_score = depths_scores[0]
    for depth, score in depths_scores[1:]:
        if score > best_score:
            best_depth, best_score = depth, score
        else:
            break
    return best_depth


def select_oracle_best(depths_scores: list[tuple[int, int]]) -> int:
    """The single best-scoring depth reached, scanning ALL depths (even
    after a dip) -- the theoretical ceiling."""
    return max(depths_scores, key=lambda ds: (ds[1], -ds[0]))[0]


def build_joined_rows(combos: list[tuple[str, str, Path, Path]]) -> list[dict]:
    """One row per example that has both confidence steps and judge scores:
    {model, dataset, id, depths_scores: [(depth, score), ...],
     depths_confidence: [{"depth","confidence"}, ...]}."""
    joined = []
    for label, dataset_label, raw_path, scored_csv in combos:
        conf_by_id = load_confidence_steps(raw_path)
        score_by_id = load_scores(scored_csv)
        matched, missing = 0, 0
        for rid, conf_steps in conf_by_id.items():
            scores = score_by_id.get(rid)
            if not scores:
                missing += 1
                continue
            depths_scores = sorted(
                [(s["depth"], scores[s["depth"]]) for s in conf_steps if s["depth"] in scores],
                key=lambda ds: ds[0],
            )
            if not depths_scores:
                missing += 1
                continue
            joined.append({
                "model": label,
                "dataset": dataset_label,
                "id": rid,
                "depths_scores": depths_scores,
                "confidence_steps": conf_steps,
            })
            matched += 1
        print(f"  {label} x {dataset_label}: {matched} example(s) joined, {missing} skipped (no matching judge score).")
    return joined


def score_at(depths_scores: list[tuple[int, int]], depth: int) -> int:
    for d, sc in depths_scores:
        if d == depth:
            return sc
    return depths_scores[0][1]


def summarize_by_depth(rows: list[dict]) -> dict:
    """Pools EVERY (depth, score) pair across all rows -- not the depth a
    strategy chose, but every depth actually reached -- so you can see
    whether the judge score tends to rise, fall, or plateau with depth."""
    by_depth: dict[int, list[int]] = {}
    for row in rows:
        for depth, score in row["depths_scores"]:
            by_depth.setdefault(depth, []).append(score)
    base = statistics.mean(by_depth[0]) if 0 in by_depth and by_depth[0] else None
    summary = {}
    for depth in sorted(by_depth):
        scores = by_depth[depth]
        mean_score = statistics.mean(scores)
        summary[depth] = {
            "n": len(scores),
            "mean_score": mean_score,
            "stdev_score": statistics.stdev(scores) if len(scores) > 1 else 0.0,
            "delta_vs_depth0": (mean_score - base) if base is not None else None,
        }
    return summary


def print_depth_table(title: str, rows: list[dict]) -> list[dict]:
    summary = summarize_by_depth(rows)
    print(f"\n--- {title}: judge score by depth level reached (pooled over every row that got there) ---")
    header = f"{'depth':>5} | {'n':>6} | {'mean_score':>10} | {'stdev':>6} | {'delta_vs_depth0':>15}"
    print(header)
    print("-" * len(header))
    out = []
    for depth in sorted(summary):
        s = summary[depth]
        delta_str = "--" if s["delta_vs_depth0"] is None or depth == 0 else f"{s['delta_vs_depth0']:+.3f}"
        print(f"{depth:>5} | {s['n']:>6} | {s['mean_score']:>10.3f} | {s['stdev_score']:>6.3f} | {delta_str:>15}")
        out.append({"scope": title, "depth": depth, "n": s["n"], "mean_score": s["mean_score"],
                     "stdev_score": s["stdev_score"],
                     "delta_vs_depth0": "" if s["delta_vs_depth0"] is None or depth == 0 else round(s["delta_vs_depth0"], 4)})
    return out


def summarize_strategy(rows: list[dict], select_fn) -> dict:
    befores, afters, deltas = [], [], []
    for row in rows:
        depths_scores = row["depths_scores"]
        chosen_depth = select_fn(row)
        before = depths_scores[0][1]
        after = score_at(depths_scores, chosen_depth)
        befores.append(before)
        afters.append(after)
        deltas.append(after - before)
    n = len(rows)
    improved = sum(1 for d in deltas if d > 0)
    regressed = sum(1 for d in deltas if d < 0)
    unchanged = n - improved - regressed
    return {
        "n": n,
        "mean_before": statistics.mean(befores) if befores else 0.0,
        "mean_after": statistics.mean(afters) if afters else 0.0,
        "mean_delta": statistics.mean(deltas) if deltas else 0.0,
        "pct_improved": 100 * improved / n if n else 0.0,
        "pct_regressed": 100 * regressed / n if n else 0.0,
        "pct_unchanged": 100 * unchanged / n if n else 0.0,
    }


def build_strategies(scan: list[float]) -> dict:
    strategies = {
        "draft_only": lambda row: 0,
        "deepest": lambda row: row["depths_scores"][-1][0],
        "incremental (stop when judge score stops rising)": lambda row: select_incremental(row["depths_scores"]),
        "oracle_best (ceiling, any depth)": lambda row: select_oracle_best(row["depths_scores"]),
    }
    for t in scan:
        strategies[f"threshold @ {t:.2f}"] = (
            lambda row, t=t: select_by_confidence(row["confidence_steps"], t)
        )
    return strategies


def print_table(title: str, rows: list[dict], strategies: dict) -> list[dict]:
    print(f"\n=== {title} ({len(rows)} example(s)) ===")
    header = f"{'strategy':<45} | {'n':>6} | {'before':>7} | {'after':>7} | {'delta':>7} | {'%improved':>10} | {'%regressed':>11} | {'%unchanged':>11}"
    print(header)
    print("-" * len(header))
    out = []
    for name, fn in strategies.items():
        s = summarize_strategy(rows, fn)
        print(f"{name:<45} | {s['n']:>6} | {s['mean_before']:>7.3f} | {s['mean_after']:>7.3f} | "
              f"{s['mean_delta']:>+7.3f} | {s['pct_improved']:>9.1f}% | {s['pct_regressed']:>10.1f}% | {s['pct_unchanged']:>10.1f}%")
        out.append({"scope": title, "strategy": name, **s})
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results-dir", default="data/results")
    p.add_argument("--scan", type=float, nargs="+", default=DEFAULT_SCAN,
                    help="Confidence thresholds to evaluate (default: %(default)s).")
    p.add_argument("--no-by-model", action="store_true", help="Skip the per-model breakdown (shown by default).")
    p.add_argument("--no-by-dataset", action="store_true", help="Skip the per-dataset breakdown (shown by default).")
    p.add_argument("--no-by-model-dataset", action="store_true",
                    help="Skip the per (model, dataset) breakdown (shown by default).")
    p.add_argument("--output", default="data/results/threshold_analysis.csv",
                    help="Save every table's rows to this CSV (default: %(default)s). Pass --output '' to skip saving.")
    args = p.parse_args()

    results_dir = Path(args.results_dir)
    combos = find_combos(results_dir)
    if not combos:
        raise SystemExit(f"No (raw results, judged CSV) pairs found in {results_dir}. "
                          "Run run_experiment.py then judge_all.py / LLM_evaluation.py first.")

    print(f"Found {len(combos)} judged (model, dataset) combination(s):")
    for label, dataset_label, _, _ in combos:
        print(f"  {label} x {dataset_label}")

    print("\nJoining confidence steps with judge scores...")
    rows = build_joined_rows(combos)
    if not rows:
        raise SystemExit("No example had both confidence steps and a matching judge score -- nothing to analyze.")

    strategies = build_strategies(args.scan)

    # Build the full list of (title, rows-subset) scopes up front, then run
    # BOTH the strategy-comparison table and the by-depth table for each --
    # keeps every view (overall/model/dataset/combo) symmetric.
    scopes: list[tuple[str, list[dict]]] = [("OVERALL (all models, all datasets pooled)", rows)]

    if not args.no_by_model:
        by_model: dict[str, list[dict]] = {}
        for row in rows:
            by_model.setdefault(row["model"], []).append(row)
        scopes += [(f"MODEL: {model}", by_model[model]) for model in sorted(by_model)]

    if not args.no_by_dataset:
        by_dataset: dict[str, list[dict]] = {}
        for row in rows:
            by_dataset.setdefault(row["dataset"], []).append(row)
        scopes += [(f"DATASET: {dataset}", by_dataset[dataset]) for dataset in sorted(by_dataset)]

    if not args.no_by_model_dataset:
        by_combo: dict[tuple[str, str], list[dict]] = {}
        for row in rows:
            by_combo.setdefault((row["model"], row["dataset"]), []).append(row)
        scopes += [(f"MODEL: {model} x DATASET: {dataset}", by_combo[(model, dataset)])
                   for model, dataset in sorted(by_combo)]

    all_csv_rows = []
    all_depth_csv_rows = []
    for title, scope_rows in scopes:
        all_csv_rows += print_table(title, scope_rows, strategies)
        all_depth_csv_rows += print_depth_table(title, scope_rows)

    print("\nNotes:")
    print("  - 'threshold @ T' is the only deployable option here (it only needs confidence, computed live).")
    print("  - 'incremental' and 'oracle_best' need the judge score to decide, so they are references/ceilings,")
    print("    not something you can gate retrieval on in production without paying for a judge call per step.")
    print("  - Pick the threshold whose row comes closest to 'incremental'/'oracle_best' on mean_after and")
    print("    pct_regressed, while keeping mean_delta positive and pct_regressed low.")

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = ["scope", "strategy", "n", "mean_before", "mean_after", "mean_delta",
                      "pct_improved", "pct_regressed", "pct_unchanged"]
        with out_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(all_csv_rows)
        print(f"\nSaved full comparison table -> {out_path}")

        depth_out_path = out_path.with_name(out_path.stem + "_by_depth" + out_path.suffix)
        depth_fieldnames = ["scope", "depth", "n", "mean_score", "stdev_score", "delta_vs_depth0"]
        with depth_out_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=depth_fieldnames)
            writer.writeheader()
            writer.writerows(all_depth_csv_rows)
        print(f"Saved by-depth score table   -> {depth_out_path}")


if __name__ == "__main__":
    main()
