#!/usr/bin/env python3
"""Completes everything the paper needs. Safe to rerun: a step whose output already exists is skipped
(resumed, for the judge); missing outputs are computed from scratch. Use --force to recompute everything.
  python run_missing.py                run every step that is still missing
  python run_missing.py --status       only show which steps are done
  python run_missing.py --only judge   one or more of: metrics inputs judge kg significance human
  python run_missing.py --force        ignore existing outputs and rerun
Works on macOS, Linux and Windows. SBERT/BERTScore use CUDA if available. The judge needs OPENAI_API_KEY."""
import argparse, glob, os, subprocess, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent
PY = sys.executable
R = lambda *p: ROOT.joinpath(*p)

def run(cmd, cwd=ROOT):
    print("   $", " ".join(str(c) for c in cmd), flush=True)
    subprocess.run([str(c) for c in cmd], cwd=cwd, check=True)

def device():
    try:
        import torch; return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception: return "cpu"

# ---- completeness checks (output present?) ----
def metrics_done():
    f = R("static", "recomputed", "out", "static_summary.csv")
    if not (f.exists() and "sbert" in f.read_text(encoding="utf-8", errors="ignore").splitlines()[0].lower()): return False
    return all(f.stat().st_mtime >= j.stat().st_mtime for j in active_results().glob("implicit_results_*.json"))

def judge_done():
    import csv; csv.field_size_limit(10**9)
    ins = sorted(glob.glob(str(R("static", "evaluation", "judge_inputs", "*_tiebreak_modes.csv"))))
    if not ins: return False
    for fp in ins:
        out = R("static", "evaluation", "judge", Path(fp).name[:-4] + "_LLM_eval.csv")
        if not out.exists(): return False
        n = sum(1 for _ in csv.DictReader(open(fp, encoding="utf-8", newline="")))
        ok = sum(1 for r in csv.DictReader(open(out, encoding="utf-8", newline=""))
                 if str(r.get("A_groundedness_score", "")).strip() and not str(r.get("LLM_raw_output", "")).startswith("ERROR"))
        if ok < n: return False
    return True

def active_results():
    return R("static", "results")

def inputs_done():
    fs = sorted(glob.glob(str(R("static", "evaluation", "judge_inputs", "*_tiebreak_modes.csv"))))
    js = list(active_results().glob("implicit_results_*.json"))
    return len(fs) >= len(js) > 0 and all(os.path.getmtime(f) >= max(os.path.getmtime(j) for j in js) for f in fs)

def kg_done(): return R("kg_generated", "data", "evaluation_all.csv").exists()
def sig_done(): return False                      # cheap statistics: always recomputed
def human_files(): return sorted(glob.glob(str(R("static", "evaluation", "human_eval", "iaa_*.csv"))))
def human_done(): return False

# ---- steps ----
def step_metrics(force):
    run([PY, "static/recomputed/evaluate_static.py", "static", "static/recomputed/out", "--sbert"])

def step_judge(force):
    if force:
        for f in glob.glob(str(R("static", "evaluation", "judge", "*_LLM_eval.csv"))): os.remove(f)
    run([PY, "static/code/LLM_judge_resume.py"])

def step_inputs(force): run([PY, "static/code/rebuild_eval_inputs.py"])

def step_kg(force):
    run([PY, "evaluate_all.py", "--method", "KG-generated=../data/results", "--gold", "../../static/data/paper_subsection.csv",
         "--output", "../data/evaluation_all.csv", "--device", device()], cwd=R("kg_generated", "code"))

def step_sig(force):
    run([PY, "judge_significance.py", "--method", "KG-generated=../data/results", "--output", "../data/judge_significance.csv"],
        cwd=R("kg_generated", "code"))

def step_human(force):
    fs = human_files()
    if not fs: print("   (no static/evaluation/human_eval/iaa_*.csv yet: skipped)"); return
    for f in fs:
        lang = Path(f).stem.split("_")[-1]; key = R("static", "evaluation", "human_eval", f"Tracking_Key_{lang}.csv")
        if key.exists(): run([PY, "human_eval_stats.py", f, "--key", key])
        else: print(f"   (no Tracking_Key_{lang}.csv for {f})")


STEPS = [("metrics", "static SBERT/BLEU/ROUGE-L per model and language", metrics_done, step_metrics),
         ("inputs", "judge inputs (baseline vs KARMA) rebuilt from the result JSONs", inputs_done, step_inputs),
         ("judge", "static LLM-as-judge (GPT-4o, resumable)", judge_done, step_judge),
         ("kg", "KG-generated full metrics (evaluation_all.csv)", kg_done, step_kg),
         ("significance", "KG-generated judge significance and stopping rules", sig_done, step_sig),
         ("human", "human evaluation stats (needs iaa_*.csv + Tracking_Key)", human_done, step_human)]
ALIAS = {"significance": "significance", "sig": "significance"}

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="+", choices=[s[0] for s in STEPS]); ap.add_argument("--force", action="store_true")
    ap.add_argument("--status", action="store_true")
    a = ap.parse_args()
    if a.status:
        for n, d, done, _ in STEPS: print(f"[{'done' if done() else 'todo'}] {n:13s} {d}")
        return
    for n, d, done, fn in STEPS:
        if a.only and n not in a.only: continue
        print(f"\n== {n}: {d}")
        if not a.force and done(): print("   already complete, skipped (use --force to rerun)"); continue
        try: fn(a.force)
        except subprocess.CalledProcessError as e:
            print(f"   !! step '{n}' failed (exit {e.returncode}); continuing with the next one"); 
    print("\nDone. Status:"); 
    for n, d, done, _ in STEPS[:3]: print(f"  [{'done' if done() else 'todo'}] {n}")
main()
