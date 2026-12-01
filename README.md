# KARMA - code to reproduce the paper

Code to reproduce the results. `static/` contains code and inputs only (dataset splits, MultiStereoGraph): no outputs.
`kg_generated/` also contains the outputs of the KG-generated runs (`kg_generated/data/`), see the last section.

    static/            main paper: MultiStereoGraph + Wikidata + ConceptNet, self-reported confidence, tau = 0.90
    kg_generated/      appendix: generated concept graph, entropy-based confidence (code + its results)

## Quick start: two parts (same commands on Windows, macOS and Linux)

    python run_generate.py          # Part 1 - static pipeline with the three models + SBERT/BLEU/ROUGE-L (no API key)
    # set the OpenAI key:  PowerShell  $env:OPENAI_API_KEY = "sk-..."    bash  export OPENAI_API_KEY=sk-...
    python run_judge.py             # Part 2 - GPT-4o judge + significance tests, needs the predictions of part 1
    python run_all.py               # both parts in sequence (--skip-judge: part 1 only)

Useful options: `python run_generate.py --models gemma3:4b` (one model), `--dataset small.csv` (quick test on another CSV with the
columns of `paper_subsection.csv`), `--dry-run` (print what would run). Both parts are resumable: rerun the same command and
finished posts / judged rows are skipped. Logs go to `logs/`. `run_*.sh` are bash equivalents of the same steps.
Models: generation with Ollama `gemma3:4b`, `qwen3:8b`, `gpt-oss:20b` (`KARMA_MODEL` selects one, default gemma3:4b);
judge GPT-4o; SBERT `paraphrase-multilingual-MiniLM-L12-v2`. KG-generated: concept graph built with `gemma4:latest`, retriever
`bert-base-multilingual-cased`.

## Setup

    python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\Activate.ps1
    pip install -r requirements_pipeline.txt                  # pipeline + evaluation
    ollama pull gemma3:4b && ollama pull qwen3:8b && ollama pull gpt-oss:20b
    export OPENAI_API_KEY=...                                 # only for the GPT-4o judge

## 1. Static pipeline (main paper)

MultiStereoGraph is `static/code/kg/output_final_filtered.ttl` (RDF, "has stereotype" triples built from the Graph split, **without the
posts of the evaluated subset**; this is the graph used by the runs). `output_final_full.ttl` is the graph built from the whole Graph
split, and `kg/filter_graph.py` derives the filtered one from it.

    cd static/code
    # choose the model in config.py (LLM_MODEL) and the input in DATASET_PATH; results go to result/implicit_results_<model>.json
    python main.py                      # resumable: saves after every post, skips ids already processed

Pipeline (`pipeline/iterative.py`): step 0 is the text-only hypothesis (accepted if its confidence is >= 0.90, otherwise retrieval starts); while confidence < 0.90
and steps < 4, the LLM proposes next nodes (b = 2), triples are retrieved from Wikidata, ConceptNet and MultiStereoGraph,
filtered by the LLM, and the explanation is regenerated with the retrieved evidence.

After the run, move `static/code/result/implicit_results_*.json` to `static/results/` (the evaluation step reads them from there).


## 2. Evaluation of the static runs

    python run_missing.py --status                 # which outputs exist
    python run_missing.py --only metrics           # SBERT, BLEU, ROUGE-L -> static/recomputed/out/static_summary.csv
    python run_missing.py --only inputs judge      # baseline-vs-KARMA pairs, then the GPT-4o judge (resumes row by row)
    python run_missing.py --only significance      # bootstrap CI, paired t-test, Holm, Cohen d_z
    python run_missing.py --only human             # needs static/evaluation/human_eval/iaa_*.csv + Tracking_Key_*.csv

`static/recomputed/evaluate_static.py` computes SBERT with `paraphrase-multilingual-MiniLM-L12-v2` (cosine). It is not BERTScore.
Tie-break between steps (`improved_max/min`) is in `static/code/create_dataset_eval.py`; the judge prompt in `static/code/LLM_evaluation.py`.

## 3. KG-generated variant (appendix)

    cd kg_generated/code
    # a) build the concept graph from the Graph split (resumable via the .progress.json file)
    python build_concept_kg.py --csv ../../static/data/dataset_split_graph.csv --output ../data/concept_kg_general.json --model gemma4:latest
    # b) prepare the test splits, run the exploration with entropy-based confidence, evaluate
    python prepare_test_splits.py --input ../../static/data/paper_subsection.csv --output-dir ../data/test_splits --seed 42
    python run_experiment.py
    python evaluate_all.py --method KG-generated=../data/results --gold ../../static/data/paper_subsection.csv --output ../data/evaluation_all.csv
    python judge_all.py
    python judge_significance.py --method KG-generated=../data/results --output ../data/judge_significance.csv

## KG-generated data included (`kg_generated/data/`)

No predictions are shipped with this archive (neither static nor KG-generated); every output is produced by the commands above.

- `test_splits/`: `paper_subsection.csv` split per source dataset (regenerated by `prepare_test_splits.py`), the test of the KG-generated runs.
- `concept_kg_general.json` (76,902 triples) and `concept_kg_general.json.progress.json`: the concept graph is **partial**.
  The builder stopped at row 7,100 of 44,290 (`completed: false`), about 16% of the Graph split. To complete it, rerun step a)
  of section 3: it resumes from the progress file (or pass `--start-row 7100`).
