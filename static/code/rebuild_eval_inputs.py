#!/usr/bin/env python3
"""Builds the judge inputs (static/evaluation/judge_inputs/*_tiebreak_modes.csv) from the raw result JSONs with the original
create_dataset_eval.py logic, so that metrics and judge both derive from the same JSONs. References come from static/data/paper_subsection.csv.
The original static/evaluation/automatic_eval/ CSVs are never modified (their Italian rows are older, English-language explanations)."""
import csv, shutil, subprocess, sys
from pathlib import Path
csv.field_size_limit(10**9)
STATIC = Path(__file__).resolve().parent.parent; CODE = STATIC / "code"
TMP = STATIC / "_rebuild_tmp"; AE = STATIC / "evaluation" / "judge_inputs"; AE.mkdir(parents=True, exist_ok=True)
shutil.rmtree(TMP, ignore_errors=True); (TMP / "result").mkdir(parents=True); (TMP / "data" / "data").mkdir(parents=True)
RESDIR = STATIC / "results"
for f in RESDIR.glob("implicit_results_*.json"): shutil.copy(f, TMP / "result" / f.name)
ref = {}
for name in ("paper_subsection.csv",):
    for r in csv.DictReader(open(STATIC / "data" / name, encoding="utf-8", newline="")): ref.setdefault(r["unique_id"], r)
with open(TMP / "data" / "data" / "dataset_split_test.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=["unique_id", "text_implied", "stereotype"]); w.writeheader()
    for k, r in ref.items(): w.writerow({"unique_id": k, "text_implied": r["text_implied"], "stereotype": r["stereotype"]})
# original script keeps only ids common to the three JSONs (1,915 of 2,000); the paper's CSVs keep every post of each model,
# so the common-id filter is replaced by the union.
src = (CODE / "create_dataset_eval.py").read_text(encoding="utf-8")
assert "common_ids = set.intersection(*all_id_sets)" in src
(TMP / "create_dataset_eval_union.py").write_text(src.replace("common_ids = set.intersection(*all_id_sets)", "common_ids = set.union(*all_id_sets)"), encoding="utf-8")
subprocess.run([sys.executable, str(TMP / "create_dataset_eval_union.py")], cwd=TMP, check=True)
for f in (TMP / "evaluation" / "automatic_eval").glob("*.csv"): shutil.copy(f, AE / f.name)
shutil.rmtree(TMP, ignore_errors=True)
print("tie-break CSVs rebuilt in", AE)
