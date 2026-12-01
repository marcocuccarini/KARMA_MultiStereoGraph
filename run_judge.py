"""PART 2 - LLM-as-judge (works on Windows, macOS and Linux, no bash needed).

GPT-4o judge (0-3 groundedness, baseline vs KARMA) on the predictions of part 1 + significance tests.
Needs static/results/implicit_results_*.json (part 1) and OPENAI_API_KEY (about 6,000 API calls, costs money).
Resumable row by row: rerun the same command, judged rows are kept and failed ones are retried.

    Windows PowerShell:  $env:OPENAI_API_KEY = "sk-..."   then   python run_judge.py
    macOS / Linux:       export OPENAI_API_KEY=sk-...      then   python run_judge.py
"""
import os, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent

def main():
    if not os.environ.get("OPENAI_API_KEY"):
        sys.exit("OPENAI_API_KEY is not set (PowerShell: $env:OPENAI_API_KEY = \"...\"; bash: export OPENAI_API_KEY=...)")
    if not list((ROOT / "static" / "results").glob("implicit_results_*.json")):
        sys.exit("No predictions in static/results/: run part 1 first (python run_generate.py)")
    cmd = [sys.executable, "run_missing.py", "--only", "inputs", "judge", "significance"]
    print("$", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=ROOT, env=dict(os.environ, PYTHONUTF8="1"), check=True)
    print("Part 2 done. Judge outputs: static/evaluation/judge/*_LLM_eval.csv")

if __name__ == "__main__":
    main()
