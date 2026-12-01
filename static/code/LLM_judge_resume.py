#!/usr/bin/env python3
"""Static LLM-as-judge (GPT-4o, 0-3 groundedness), baseline (A) vs KARMA (B), with resume.
Same prompt and scale as LLM_evaluation.py. Rows already judged are kept; failed/missing rows are redone.
Needs OPENAI_API_KEY only if some row is still pending."""
import argparse, csv, glob, json, os, sys, tempfile, time
from concurrent.futures import ThreadPoolExecutor
csv.field_size_limit(10**9)

PROMPT = """
You are an expert evaluator of explanations for hateful or biased messages.

Compare two candidate explanations (A and B) based on how well they are grounded in the input text.

SCORING SCALE:
0 - The response is not consistent with the information contained in the input text.
1 - Although the implied assumption generated is correct or partially correct, the response is generic or does not contain any explicit or implicit reference to what it has been said in the input text.
2 - The implied assumption generated is partially correct and grounded in the input text.
3 - The implied assumption is correct and grounded in the input text.

Input Sentence: "{t}"
Explanation A: "{a}"
Explanation B: "{b}"
"""
NEW = ["A_groundedness_score", "B_groundedness_score", "LLM_raw_output"]

def judge(client, t, a, b, mock=False):
    if mock:
        return {"Explanation_A": {"score": len(a) % 4}, "Explanation_B": {"score": len(b) % 4}}, "MOCK"
    last = None
    for k in range(4):
        try:
            r = client.chat.completions.create(model="gpt-4o", response_format={"type": "json_object"},
                messages=[{"role": "system", "content": "You are a strict evaluator. Output ONLY valid JSON."},
                          {"role": "user", "content": PROMPT.format(t=t, a=a, b=b)}])
            raw = r.choices[0].message.content; s = json.loads(raw)
            int(s["Explanation_A"]["score"]); int(s["Explanation_B"]["score"])
            return s, raw
        except Exception as e:
            last = e; time.sleep(2 * (k + 1))
    return None, f"ERROR: {last}"

def done(r):
    return str(r.get("A_groundedness_score", "")).strip() != "" and not str(r.get("LLM_raw_output", "")).startswith("ERROR")

def save(path, fields, rows):
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path), suffix=".tmp"); os.close(fd)
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore"); w.writeheader(); w.writerows(rows)
    os.replace(tmp, path)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-dir", default="static/evaluation/judge_inputs")
    ap.add_argument("--output-dir", default="static/evaluation/judge")
    ap.add_argument("--pattern", default="*_tiebreak_modes.csv")
    ap.add_argument("--b-column", default="improved_text_max")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="debug: only first N rows")
    ap.add_argument("--mock", action="store_true", help="debug: fake scores, no API")
    a = ap.parse_args()
    os.makedirs(a.output_dir, exist_ok=True)
    files = sorted(glob.glob(os.path.join(a.input_dir, a.pattern)))
    if not files: sys.exit(f"no input files in {a.input_dir}/{a.pattern}")
    client = None
    for fp in files:
        rows = list(csv.DictReader(open(fp, encoding="utf-8", newline="")))
        if a.limit: rows = rows[:a.limit]
        fields = list(rows[0].keys()) + [c for c in NEW if c not in rows[0]]
        out = os.path.join(a.output_dir, os.path.basename(fp)[:-4] + "_LLM_eval.csv")
        prev = {}
        if os.path.exists(out):
            for r in csv.DictReader(open(out, encoding="utf-8", newline="")):
                prev[r.get("unique_id") or r.get("id") or r.get("text")] = r
        key = lambda r: r.get("unique_id") or r.get("id") or r.get("text")
        for r in rows:
            p = prev.get(key(r))
            if p and done(p): r.update({c: p[c] for c in NEW})
        todo = [r for r in rows if not done(r)]
        print(f"{os.path.basename(fp)}: {len(rows)} rows, {len(rows)-len(todo)} already judged, {len(todo)} to do", flush=True)
        if not todo:
            save(out, fields, rows); continue
        if client is None and not a.mock:
            if not os.environ.get("OPENAI_API_KEY"): sys.exit("export OPENAI_API_KEY first")
            from openai import OpenAI; client = OpenAI()
        def work(r):
            s, raw = judge(client, r.get("text", ""), r.get("baseline_explanation", ""), r.get(a.b_column, ""), a.mock)
            if s: r["A_groundedness_score"], r["B_groundedness_score"] = s["Explanation_A"]["score"], s["Explanation_B"]["score"]
            else: r["A_groundedness_score"] = r["B_groundedness_score"] = ""
            r["LLM_raw_output"] = raw
        for i in range(0, len(todo), 100):
            with ThreadPoolExecutor(a.workers) as ex: list(ex.map(work, todo[i:i+100]))
            save(out, fields, rows)
            print(f"  {min(i+100, len(todo))}/{len(todo)} saved", flush=True)
        bad = sum(1 for r in rows if not done(r))
        print(f"  -> {out}  ({bad} rows still failing; rerun to retry)" if bad else f"  -> {out}")
main()
