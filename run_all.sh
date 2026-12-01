#!/usr/bin/env bash
# Runs both parts: bash run_generate.sh (pipeline + metrics), then bash run_judge.sh (GPT-4o judge).
# Usage: bash run_all.sh [--skip-judge]
set -e
cd "$(dirname "$0")"
bash run_generate.sh
[ "$1" = "--skip-judge" ] || bash run_judge.sh
