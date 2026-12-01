#!/usr/bin/env bash
# PART 1 - generation: runs the static pipeline with the three models, then the automatic metrics (SBERT, BLEU, ROUGE-L).
# Needs: Ollama running with gemma3:4b, qwen3:8b and gpt-oss:20b pulled; internet (Wikidata, ConceptNet). No API key needed.
# Resumable: rerun the same command and finished posts are skipped.   Usage: bash run_generate.sh
set -e
cd "$(dirname "$0")"
PY=${PYTHON:-python}
mkdir -p logs static/results
for MODEL in gemma3:4b qwen3:8b gpt-oss:20b; do
  echo "=== static pipeline: $MODEL ==="
  (cd static/code && KARMA_MODEL="$MODEL" $PY main.py 2>&1 | tee -a "../../logs/run_${MODEL//[:.]/_}.log")
done
cp static/code/result/implicit_results_*.json static/results/
$PY run_missing.py --only metrics
echo "Part 1 done. Predictions: static/results/   Metrics: static/recomputed/out/static_summary.csv"
echo "Next: export OPENAI_API_KEY=... && bash run_judge.sh"
