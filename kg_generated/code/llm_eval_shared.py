"""Shared, dependency-free helpers used by both LLM_evaluation.py (which
calls the OpenAI API) and summarize_LLM_eval_output.py (which only reads a
CSV already produced by it). Kept import-light on purpose: summarize_LLM_eval_output.py
makes no API calls and must not require the `openai` package to be installed
just to import step-summary logic.
"""
import csv
import statistics


def format_triples(triples: list) -> str:
    """Render retrieved_triples as one human-readable string, e.g.
    '(a) --[r]--> (b); (c) --[r2]--> (d)', so it can travel through a CSV
    cell instead of being reduced to a bare count."""
    parts = []
    for t in triples or []:
        if isinstance(t, (list, tuple)) and len(t) == 3:
            s, r, o = t
            parts.append(f"({s}) --[{r}]--> ({o})")
        else:
            parts.append(str(t))
    return "; ".join(parts)


def load_step_rows(results_path: str, source_text_map: dict | None = None) -> list[dict]:
    """Expand each results JSONL record (test_implicit_explanations.py output)
    into one row per step: id, step, input_text, explanation, num_triples,
    triples_used (the actual triples, not just their count).

    input_text comes from the record itself (--include-input-text) or, if
    missing, from source_text_map[id] (built from --source-csv)."""
    import json
    rows = []
    with open(results_path, encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                print(f"[WARN] Skipping line {line_no}: not valid JSON.")
                continue
            rid = str(record.get("id", ""))
            input_text = record.get("input_text")
            if not input_text and source_text_map is not None:
                input_text = source_text_map.get(rid, "")
            input_text = input_text or ""
            for step in record.get("steps", []):
                retrieved = step.get("retrieved_triples") or []
                rows.append({
                    "id": rid,
                    "step": step.get("depth", 0),
                    "input_text": input_text,
                    "explanation": step.get("explanation", ""),
                    "num_triples": len(retrieved),
                    "triples_used": format_triples(retrieved),
                })
    return rows


def load_source_text_map(source_csv: str, id_column: str, text_column: str) -> dict:
    text_map = {}
    with open(source_csv, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            rid = (row.get(id_column) or "").strip()
            if rid:
                text_map[rid] = (row.get(text_column) or "").strip()
    return text_map


def summarize_by_step(step_rows: list[dict]) -> dict:
    """Group scored step rows by step index; each row must carry a numeric
    'groundedness_score'. Returns {step: {n, mean_groundedness,
    stdev_groundedness, mean_num_triples}}."""
    by_step: dict[int, list[dict]] = {}
    for row in step_rows:
        by_step.setdefault(int(row["step"]), []).append(row)
    summary = {}
    for step in sorted(by_step):
        rows = by_step[step]
        scores = [float(r["groundedness_score"]) for r in rows]
        triples = [float(r.get("num_triples", 0)) for r in rows]
        mean_score = statistics.mean(scores)
        stdev_score = statistics.stdev(scores) if len(scores) > 1 else 0.0
        summary[step] = {
            "n": len(rows),
            "mean_groundedness": mean_score,
            "stdev_groundedness": stdev_score,
            "mean_num_triples": statistics.mean(triples) if triples else 0.0,
        }
    return summary


def print_step_summary(summary: dict) -> None:
    base = summary.get(0, {}).get("mean_groundedness")
    print(f"\n{'step':>4} | {'n':>5} | {'mean groundedness':>18} | {'stdev':>6} | {'mean n. triples':>15} | {'delta vs step 0':>15}")
    print("-" * 78)
    for step in sorted(summary):
        s = summary[step]
        delta = "--" if base is None or step == 0 else f"{s['mean_groundedness'] - base:+.2f}"
        print(f"{step:>4} | {s['n']:>5} | {s['mean_groundedness']:>18.3f} | {s['stdev_groundedness']:>6.3f} | {s['mean_num_triples']:>15.2f} | {delta:>15}")


def save_step_summary(summary: dict, path: str) -> None:
    base = summary.get(0, {}).get("mean_groundedness")
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["step", "n", "mean_groundedness", "stdev_groundedness", "mean_num_triples", "delta_vs_step0"])
        for step in sorted(summary):
            s = summary[step]
            delta = "" if base is None or step == 0 else round(s["mean_groundedness"] - base, 4)
            writer.writerow([step, s["n"], round(s["mean_groundedness"], 4), round(s["stdev_groundedness"], 4),
                              round(s["mean_num_triples"], 4), delta])
