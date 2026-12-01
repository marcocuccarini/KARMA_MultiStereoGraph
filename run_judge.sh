#!/usr/bin/env bash
# PART 2 - LLM-as-judge (GPT-4o, 0-3 groundedness, baseline vs KARMA) + significance tests.
# Needs the predictions of part 1 in static/results/ and OPENAI_API_KEY (about 6,000 API calls, costs money).
# Resumable row by row: rerun the same command and already judged rows are kept, failed ones are retried.
set -e
cd "$(dirname "$0")"
PY=${PYTHON:-python}
[ -n "$OPENAI_API_KEY" ] || { echo "OPENAI_API_KEY is not set"; exit 1; }
ls static/results/implicit_results_*.json >/dev/null 2>&1 || { echo "No predictions in static/results/: run part 1 first (bash run_generate.sh)"; exit 1; }
$PY run_missing.py --only inputs judge significance
echo "Part 2 done. Judge outputs: static/evaluation/judge/*_LLM_eval.csv"
