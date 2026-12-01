TOP_N_PER_SOURCE = 15
import os, re
STER_URI = "http://example.org/ster#"
LLM_MODEL = os.environ.get("KARMA_MODEL", "gemma3:4b")   # e.g. KARMA_MODEL=qwen3:8b python main.py
DATASET_PATH = os.environ.get("KARMA_DATASET", "../data/paper_subsection.csv")
safe_model_name = re.sub(r'[^a-zA-Z0-9_-]', '_', LLM_MODEL)  # replaces : or . with _
RESULTS_PATH = f"result/implicit_results_{safe_model_name}.json"
CACHE_FILE = "wikidata_cache.json"
LOCAL_KG_PATH = os.environ.get("KARMA_LOCAL_KG", "kg/output_final_filtered.ttl")   # MultiStereoGraph without the posts of paper_subsection.csv

