"""Recover questions whose Wikipedia retrieval silently failed and got stuck
empty in results_wikipedia_only/ (see README point 21).

WHAT THIS DOES
--------------
For every (model, dataset) combination:
  1. Loads the shared wiki-pages cache (results_wikipedia_only/<model>/<dataset>.json)
     and the test dataset itself, and finds every question whose cached
     retrieval result is empty ({}): a "bad" question.
  2. Removes those entries from the cache, so the next run of
     pipeline_test.py / pipeline_baselines_arg.py actually retries retrieval
     for them instead of replaying the cached failure (this is now safe
     thanks to the fix in classes/running.py / classes/baseline_argmethods.py:
     an empty result is no longer written back to the cache, so a second
     failure in a row won't re-stick).
  3. Deletes the corresponding graph_<idx>.json files (for pipeline_test.py
     AND both pipeline_baselines_arg.py baselines, which share the same
     retrieval cache and qid scheme), so they are rebuilt from scratch
     instead of being silently resumed as "no evidence".
  4. Truncates each predictions_file (and, for pipeline_test.py, the
     per-row pages_and_introductions.jsonl export) back to just before the
     FIRST bad position.

IMPORTANT LIMITATION -- read before running
--------------------------------------------
The checkpoint/resume mechanism in this project is a plain PREFIX: a run
always resumes from "however many predictions are already saved", in
order. There is no way to patch a single row in the middle while keeping
everything after it untouched. So if question #12 out of 500 is bad, this
script truncates back to question #11 -- which means questions #12-#500
will ALL be reprocessed on the next run, not just #12. If most of them
were already correct, their LLM calls are simply repeated (same inputs,
same anti-memorization seeds, so you should get the same answers back for
anything that wasn't actually broken) -- this is extra compute time, not
data loss, but it is not free. If the bad rows are heavily concentrated
near the end of a run (the common case: see README point 21 -- once one
fails, the symptom tends to persist for everything after), this is cheap.
If they are scattered near the very start, it is roughly a full rerun --
in that case you may prefer regenerate_all.sh instead.

USAGE
-----
    python repair_failed_retrieval.py                  # check + repair everything
    python repair_failed_retrieval.py --dry-run         # report only, change nothing
    python repair_failed_retrieval.py --model phi4-mini --dataset sciq
"""

import argparse
import json
from pathlib import Path

from configuration.hyperparameters import models as ALL_MODELS, model_dir_name

SPLIT_DIR = Path("split_datasets")
RESULTS_DIR = Path("results")
GRAPHS_DIR = Path("graphs")
WIKI_CACHE_DIR = Path("results_wikipedia_only")

# Same test datasets as pipeline_test.py / pipeline_baselines_arg.py.
ALL_DATASETS = [
    ("arc-challenge", "arc-challenge_test.json"),
    ("qasc", "qasc_test.json"),
    ("sciq", "sciq_test.json"),
    ("arc-easy", "arc-easy_test.json"),
    ("plausible_qa", "plausible_qa_test.json"),
]

# (graph-dir suffix, predictions-file suffix) for every pipeline that shares
# this dataset's retrieval cache and qid scheme (see README point 21).
TARGETS = [
    ("", "_test_predictions.json"),                      # pipeline_test.py (RUC-QA)
    ("_argrag_style", "_argrag_style_test_predictions.json"),     # pipeline_baselines_arg.py
    ("_argllms_style", "_argllms_style_test_predictions.json"),   # pipeline_baselines_arg.py
]


def _load_predictions(path):
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    preds = data.get("predictions", data) if isinstance(data, dict) else data
    return preds if isinstance(preds, list) else []


def _save_predictions(path, preds):
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"predictions": preds}, f, indent=2, ensure_ascii=False)


def repair_one(model, dataset_name, test_filename, dry_run=False):
    model_name = model_dir_name(model)
    dataset_path = SPLIT_DIR / test_filename
    cache_path = WIKI_CACHE_DIR / model_name / f"{dataset_name}.json"

    if not dataset_path.exists():
        print(f"[SKIP] {model}/{dataset_name}: {dataset_path} not found.")
        return
    if not cache_path.exists():
        print(f"[SKIP] {model}/{dataset_name}: no wiki cache at {cache_path} yet.")
        return

    with open(dataset_path, "r", encoding="utf-8") as f:
        dataset = json.load(f)
    with open(cache_path, "r", encoding="utf-8") as f:
        wiki_cache = json.load(f)

    bad_positions = []
    bad_qids = []
    for idx, ex in enumerate(dataset, start=1):
        qid = str(ex.get("index", idx))
        if qid in wiki_cache and not wiki_cache[qid]:
            bad_positions.append(idx)
            bad_qids.append(qid)

    if not bad_positions:
        print(f"[OK] {model}/{dataset_name}: no empty-retrieval entries in the cache.")
        return

    cut = min(bad_positions) - 1
    print(f"[REPAIR] {model}/{dataset_name}: {len(bad_positions)} empty-retrieval question(s) "
          f"found (first at position {cut + 1}/{len(dataset)}).")
    if dry_run:
        print(f"         positions: {bad_positions}")
        print("         (dry run -- nothing changed)")
        return

    # 1. Clean the shared wiki cache.
    for qid in bad_qids:
        del wiki_cache[qid]
    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump(wiki_cache, f, ensure_ascii=False)
    print(f"  removed {len(bad_qids)} empty entries from {cache_path}")

    # 2. For every pipeline sharing this cache (test + both arg baselines):
    #    delete stale graphs and truncate predictions/export back to `cut`.
    for graph_suffix, predictions_suffix in TARGETS:
        graph_dir = GRAPHS_DIR / model_name / f"{dataset_name}{graph_suffix}"
        predictions_file = RESULTS_DIR / model_name / f"{dataset_name}{predictions_suffix}"

        removed_graphs = 0
        for pos in range(cut + 1, len(dataset) + 1):
            gpath = graph_dir / f"graph_{pos}.json"
            if gpath.exists():
                gpath.unlink()
                removed_graphs += 1
        if removed_graphs:
            print(f"  [{graph_dir}] deleted {removed_graphs} graph file(s) from position {cut + 1} onward")

        preds = _load_predictions(predictions_file)
        if preds is not None and len(preds) > cut:
            _save_predictions(predictions_file, preds[:cut])
            print(f"  [{predictions_file}] truncated {len(preds)} -> {cut} rows")

        # Only pipeline_test.py writes this per-row export (no suffix).
        if graph_suffix == "":
            export_name = dataset_name.strip().lower().replace(" ", "_")
            intro_path = graph_dir / f"{export_name}_pages_and_introductions.jsonl"
            if intro_path.exists():
                with open(intro_path, "r", encoding="utf-8") as f:
                    lines = f.readlines()
                if len(lines) > cut:
                    with open(intro_path, "w", encoding="utf-8") as f:
                        f.writelines(lines[:cut])
                    print(f"  [{intro_path}] truncated {len(lines)} -> {cut} lines")

    print(f"  -> rerun pipeline_test.py and/or pipeline_baselines_arg.py for "
          f"{model}/{dataset_name}: it will resume from row {cut + 1} and reprocess "
          f"the rest with the fixed retrieval code.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", action="append", help="Limit to this model (repeatable). Default: every model in configuration/hyperparameters.py.")
    parser.add_argument("--dataset", action="append", help="Limit to this dataset name (repeatable). Default: all 5 test datasets.")
    parser.add_argument("--dry-run", action="store_true", help="Only report what would be done; change nothing on disk.")
    args = parser.parse_args()

    target_models = args.model or ALL_MODELS
    target_datasets = [d for d in ALL_DATASETS if not args.dataset or d[0] in args.dataset]

    for model in target_models:
        for dataset_name, test_filename in target_datasets:
            repair_one(model, dataset_name, test_filename, dry_run=args.dry_run)
