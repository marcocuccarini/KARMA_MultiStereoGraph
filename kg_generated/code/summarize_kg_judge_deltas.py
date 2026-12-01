#!/usr/bin/env python3
"""Answer "does the KG step actually help?" from real judged output.

Input: a .judged.jsonl file produced by
    judge_kg_explanations_ollama.py --judge-steps ...
(each row's "step_evaluations" is a 1-5 correctness score per depth, with
step_evaluations[0] = the graph-free draft and step_evaluations[-1] = the
final explanation actually returned).

This computes, per row, delta = final_correctness - baseline_correctness,
then reports the aggregate -- this is the direct, current-code equivalent
of the "kg_improvement_delta" metric that originally showed the KG step
making explanations WORSE (negative delta at every depth) before the
NaN/entropy/malformed-triple/accept-reject-gate/grounding fixes existed.
Re-running this after those fixes is how to check whether the approach is
now a genuine net positive rather than just "no longer actively harmful".

Usage:
    python summarize_kg_judge_deltas.py --judged data/implicit_test_results.judged.jsonl
"""
from __future__ import annotations
import argparse, json, statistics
from pathlib import Path


def load_rows(path: Path) -> list[dict]:
    rows = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except ValueError:
            print(f"[WARN] Skipping line {line_no}: not valid JSON.")
    return rows


def extract_deltas(rows: list[dict]) -> list[dict]:
    """One entry per row with usable step_evaluations: baseline/final
    correctness, delta, and whether the KG step actually ran (more than one
    step means at least one hop was accepted; a single step means the KG
    step never produced anything the accept/reject gate kept, and the
    delta is trivially 0 -- kept separate below rather than silently
    diluting the "did it help when it ran" number)."""
    out = []
    for row in rows:
        steps = row.get("step_evaluations")
        if not isinstance(steps, list) or not steps:
            continue
        scores = [s.get("correctness_score") for s in steps if isinstance(s.get("correctness_score"), int)]
        if not scores:
            continue
        baseline, final = scores[0], scores[-1]
        out.append({
            "id": row.get("id"),
            "baseline_correctness": baseline,
            "final_correctness": final,
            "delta": final - baseline,
            "used_kg": len(steps) > 1,
            "step_count": len(steps),
        })
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--judged", required=True, help="A .judged.jsonl file from judge_kg_explanations_ollama.py --judge-steps.")
    args = p.parse_args()

    rows = load_rows(Path(args.judged))
    if not rows:
        p.error(f"No usable rows found in {args.judged}.")
    deltas = extract_deltas(rows)
    if not deltas:
        p.error(
            f"None of the {len(rows)} row(s) in {args.judged} had usable step_evaluations. "
            "Was this file produced with --judge-steps (or --only-steps)?"
        )

    all_deltas = [d["delta"] for d in deltas]
    used = [d for d in deltas if d["used_kg"]]
    unused = [d for d in deltas if not d["used_kg"]]

    print(f"Loaded {len(rows)} judged row(s); {len(deltas)} had usable step_evaluations.")
    print(f"  {len(used)} row(s) actually used the KG step (>=1 hop accepted, i.e. depth_reached >= 1)")
    print(f"  {len(unused)} row(s) stayed graph-free (delta is trivially 0 for these)")
    print()

    print("Overall (matches the original headline metric, ALL rows, including graph-free ones):")
    print(f"  mean delta = {statistics.mean(all_deltas):+.3f}")
    if len(all_deltas) > 1:
        print(f"  stdev      = {statistics.stdev(all_deltas):.3f}")

    if used:
        used_deltas = [d["delta"] for d in used]
        improved = sum(1 for d in used_deltas if d > 0)
        unchanged = sum(1 for d in used_deltas if d == 0)
        regressed = sum(1 for d in used_deltas if d < 0)
        print()
        print(f"Among the {len(used)} row(s) where the KG step actually ran (the real signal to look at):")
        print(f"  mean delta = {statistics.mean(used_deltas):+.3f}"
              + (f"   stdev = {statistics.stdev(used_deltas):.3f}" if len(used_deltas) > 1 else ""))
        print(f"  mean baseline correctness = {statistics.mean(d['baseline_correctness'] for d in used):.3f}")
        print(f"  mean final correctness    = {statistics.mean(d['final_correctness'] for d in used):.3f}")
        print(f"  improved: {improved}/{len(used)} ({100 * improved / len(used):.0f}%)")
        print(f"  unchanged: {unchanged}/{len(used)} ({100 * unchanged / len(used):.0f}%)")
        print(f"  regressed: {regressed}/{len(used)} ({100 * regressed / len(used):.0f}%)")
        print()
        if regressed:
            print("Rows where the KG step made things WORSE (worth reading individually):")
            for d in used:
                if d["delta"] < 0:
                    print(f"  id={d['id']}  baseline={d['baseline_correctness']} -> final={d['final_correctness']}  delta={d['delta']:+d}")
    else:
        print()
        print("No row actually used the KG step in this file -- nothing to conclude about benefit yet. "
              "This usually means --confidence-threshold is still miscalibrated for this run "
              "(see calibrate_confidence_threshold.py) or every candidate this run scored below "
              "the usefulness threshold.")

    print()
    print("Verdict:")
    if not used:
        print("  Inconclusive -- the KG step never actually ran on this sample.")
    else:
        mean_used = statistics.mean(d["delta"] for d in used)
        if mean_used > 0.05:
            print(f"  NET POSITIVE: mean delta {mean_used:+.3f} among rows where the KG step ran.")
        elif mean_used < -0.05:
            print(f"  NET NEGATIVE: mean delta {mean_used:+.3f} among rows where the KG step ran -- "
                  "investigate the regressed rows printed above before trusting this pipeline's output.")
        else:
            print(f"  ROUGHLY NEUTRAL: mean delta {mean_used:+.3f} -- the KG step isn't clearly helping "
                  "or hurting on this sample; a larger sample or a closer look at individual regressed/"
                  "improved rows would help before drawing a conclusion.")


if __name__ == "__main__":
    main()
