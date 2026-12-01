#!/usr/bin/env bash
# Installs every Python dependency (macOS / Linux / Git Bash / WSL).
set -e
cd "$(dirname "$0")"
python3 -m venv .venv 2>/dev/null || python -m venv .venv
source .venv/bin/activate 2>/dev/null || source .venv/Scripts/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python -c "import nltk; nltk.download('punkt', quiet=True)" || true
echo "OK. Activate with: source .venv/bin/activate"
