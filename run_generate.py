"""PART 1 - generation (works on Windows, macOS and Linux, no bash needed).

Runs the static pipeline (static/code/main.py) with the three models, copies the predictions to static/results/ and computes
the automatic metrics (SBERT, BLEU, ROUGE-L). No API key needed. Resumable: rerun the same command, finished posts are skipped.

    python run_generate.py                          # all three models + metrics
    python run_generate.py --models gemma3:4b       # one model
    python run_generate.py --dataset small.csv      # quick test on another CSV (same columns as paper_subsection.csv)
    python run_generate.py --skip-metrics           # only the pipeline
    python run_generate.py --dry-run                # print what would run

Needs: Ollama running with gemma3:4b, qwen3:8b and gpt-oss:20b pulled; internet (Wikidata, ConceptNet).
"""
import argparse, os, re, shutil, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODELS = ["gemma3:4b", "qwen3:8b", "gpt-oss:20b"]

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", default=MODELS)
    ap.add_argument("--dataset", help="CSV to run instead of static/data/paper_subsection.csv")
    ap.add_argument("--skip-metrics", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    (ROOT / "logs").mkdir(exist_ok=True)
    (ROOT / "static" / "results").mkdir(parents=True, exist_ok=True)
    for m in a.models:
        env = dict(os.environ, KARMA_MODEL=m, PYTHONUTF8="1")
        if a.dataset:
            env["KARMA_DATASET"] = str(Path(a.dataset).resolve())
        log = ROOT / "logs" / ("run_" + re.sub(r"[:.]", "_", m) + ".log")
        print(f"=== static pipeline: {m}   (log: {log}) ===", flush=True)
        if a.dry_run:
            print(f"   (static/code) KARMA_MODEL={m} {sys.executable} main.py"); continue
        with open(log, "a", encoding="utf-8") as lf:
            p = subprocess.Popen([sys.executable, "main.py"], cwd=ROOT / "static" / "code", env=env,
                                 stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
            for line in p.stdout:
                sys.stdout.write(line); lf.write(line)
            if p.wait() != 0:
                sys.exit(f"main.py failed for {m} (exit {p.returncode}). Fix the error above and rerun the same command: it resumes.")
    res = ROOT / "static" / "code" / "result"
    files = sorted(res.glob("implicit_results_*.json")) if res.exists() else []
    for f in files:
        if not a.dry_run:
            shutil.copy2(f, ROOT / "static" / "results" / f.name)
    print(f"copied {len(files)} prediction file(s) to static/results/")
    if not a.skip_metrics:
        cmd = [sys.executable, "run_missing.py", "--only", "metrics"]
        print("$", " ".join(cmd), flush=True)
        if not a.dry_run:
            subprocess.run(cmd, cwd=ROOT, env=dict(os.environ, PYTHONUTF8="1"), check=True)
    print("Part 1 done. Metrics: static/recomputed/out/static_summary.csv\nNext: set OPENAI_API_KEY, then  python run_judge.py")

if __name__ == "__main__":
    main()
