"""Both parts in sequence: python run_all.py [--skip-judge]"""
import subprocess, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent
subprocess.run([sys.executable, "run_generate.py"], cwd=ROOT, check=True)
if "--skip-judge" not in sys.argv:
    subprocess.run([sys.executable, "run_judge.py"], cwd=ROOT, check=True)
