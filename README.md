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

Input data (`static/data/`), one version only: `dataset.csv` (all rows), `dataset_split_graph.csv` (Graph split, builds MultiStereoGraph)
and **`paper_subsection.csv`, the test set of the paper (default input of every run)**: 2,843 rows = SBIC 1,476 + IHC 421 (English, 1,897) and
Open Stereotypes 916 + ImplicIT-Mis 30 (Italian, 946). Rows and number of targets per dataset match the dataset table of the paper
(263 and 102 targets for SBIC and IHC). The reference explanations used by all metrics and by the judge are in this same file.
The column `in_graph` is 1 when the post text is also in the Graph split / the full MultiStereoGraph (annotations of the same post
were split between Graph and Test, so 2,500 of the 2,843 rows have this overlap). To avoid evaluating on posts that are in the graph,
the runs use `kg/output_final_filtered.ttl`: `kg/filter_graph.py` removes the 2,477 graph situations whose post is in
`paper_subsection.csv` and the statement-target links that only they supported (4,304 of 30,757 links; 4,141 statement nodes dropped);
the triples go from 182,512 to 152,625. Nothing is added: it is a subgraph of the full graph. Statements shared with other posts stay, so
the expected statement can still be retrieved when other posts express it (rows where it is retrievable from the target: 1,868 of 2,843
with the full graph, 1,546 with the filtered one).

**Target normalization.** The dataset targets are dataset-specific labels (`black folks`, `immigrati`, `rom_sinti`). At step 1 the
MultiStereoGraph is queried with the original label (the graph is keyed on it), while Wikidata and ConceptNet receive a canonical
English concept (`Black people`, `immigrants`, `Romani people`). The mapping is in `static/code/normalization/target_canonical.json`
(748 entries, covering every target of the two test splits; edit it by hand if you want different concepts) and the rules are in
`static/code/utils/target_canon.py`. Targets that name no concrete group (`Not specified`) skip the external graphs.
Entity names proposed by the model for the next hops are asked in English also for Italian rows.

**Reproducibility.** `pipeline/iterative.py` implements the method as described in the paper: the three prompts of the appendix
(with Italian translations for Italian rows), step 0 accepted when confidence >= tau, and MultiStereoGraph queried only with the
dataset target (never with entities proposed by the model). The results of the paper can be reproduced with this code. Small
variations in the scores are expected, because LLM generation is not deterministic (and Wikidata/ConceptNet answers can change over time).

Note: `kg/wikidata.py`, `kg/conceptnet.py` and `kg/explorer.py` are re-implementations of the Wikidata, ConceptNet and retrieval clients.
They follow the cache format and the stored results (the local MultiStereoGraph retrieval reproduces 94% of the selected local
triples of the original runs; Wikidata is served from `wikidata_cache.json` when present). 


### Generation settings and robustness (static pipeline)

`static/code/llm/ollama_client.py` fixes the settings explicitly: `temperature=0`, `seed=0`, `num_ctx=8192`, `num_predict=2048`
(override with `KARMA_TEMPERATURE`, `KARMA_SEED`, `KARMA_NUM_CTX`, `KARMA_NUM_PREDICT`) and the reasoning mode: off for `qwen3:8b`,
`low` for `gpt-oss:20b` (it cannot be disabled), not applicable to `gemma3:4b`. Failed calls are retried 4 times, changing temperature and seed each time and using a repeat penalty of 1.1 (gemma3:4b sometimes aborts with "token repeat limit reached"; a retry with identical sampling would abort again). If a model
answer is not valid JSON or misses a required key, the call is repeated up to 2 times; if it still fails, confidence is 0 and the step
is flagged `parse_failed: true`. The raw output of every failed attempt is appended to `static/code/logs/parse_failures.jsonl`,
so a confidence of 0 can always be traced to its cause.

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
