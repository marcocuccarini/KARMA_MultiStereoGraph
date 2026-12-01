#!/usr/bin/env python3
"""
Sanity check: is ArgRUC's graph, for a given question, literally the
argument-by-argument prefix of the ArgRAG-style graph for the SAME
question?

2026-09-28: ArgRAG-style is now DEFINED as the per-page iterative
extraction loop with no early stop (the former separate
"ArgRAG-iterative-style" ablation baseline was merged into it -- see
classes/baseline_argmethods.py). So this check now compares against the
regular `<dataset>_argrag_style` folder directly, not a separate
`_argrag_iterative_style` one.

Run this from inside "cartella senza nome" (same directory as
pipeline_val.py / pipeline_test.py / pipeline_baselines_arg.py), AFTER
regenerating results with regenerate_all.sh, once the
`graphs/<model>/<dataset>` (adaptive) and
`graphs/<model>/<dataset>_argrag_style` folders both exist from the SAME
run (same wiki_cache / retrieval, same anti-memorization seed).

Logic: for each question, take ArgRUC's final argument texts (in the order
they were added -- A0, A1, A2, ... by node id) and check that they appear,
in the same order, as a PREFIX of the argrag_style graph's argument texts
for the same question index. If ArgRUC used k pages before stopping, the
first (up to MAX_ARGUMENTS * k) arguments of the argrag_style baseline
should match ArgRUC's arguments exactly.

Reports: fraction of questions where the prefix property holds exactly,
where it holds up to reordering/dedup noise, and where it clearly breaks
(different extraction, not just different length) -- with a few concrete
counterexamples printed for debugging.

Usage:
    python verify_subset_property.py [path/to/graphs]

If no path is given, defaults to "graphs" (relative to the current
working directory, i.e. the project root).
"""
import json
import re
import sys
from pathlib import Path
import pandas as pd

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("graphs")


def norm(s):
    return re.sub(r"\s+", " ", s.strip().lower())


def arg_sequence(graph_json):
    """Argument node texts, ordered by numeric suffix of their node id (A0, A1, ...)."""
    args = [(k, v) for k, v in graph_json.get("nodes", {}).items() if v.get("type") == "argument"]
    args.sort(key=lambda kv: int(re.search(r"\d+", kv[0]).group()))
    return [norm(v["text"]) for _, v in args]


def check_dataset(model, dataset):
    adaptive_dir = ROOT / model / dataset
    iterative_dir = ROOT / model / f"{dataset}_argrag_style"
    if not adaptive_dir.exists() or not iterative_dir.exists():
        return None

    rows = []
    for gfile in sorted(adaptive_dir.glob("graph_*.json"),
                         key=lambda p: int(re.search(r"\d+", p.name).group())):
        idx = int(re.search(r"\d+", gfile.name).group())
        iter_file = iterative_dir / f"graph_{idx}.json"
        if not iter_file.exists():
            continue
        try:
            adaptive_graph = json.loads(gfile.read_text(encoding="utf-8"))
            iterative_graph = json.loads(iter_file.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue

        ruc_seq = arg_sequence(adaptive_graph)
        iter_seq = arg_sequence(iterative_graph)

        exact_prefix = iter_seq[:len(ruc_seq)] == ruc_seq
        # looser check: same multiset of texts in the prefix window (order-robust)
        set_prefix = set(iter_seq[:len(ruc_seq)]) == set(ruc_seq)
        subset_anywhere = set(ruc_seq).issubset(set(iter_seq))

        rows.append({
            "model": model, "dataset": dataset, "graph_idx": idx,
            "ruc_n_args": len(ruc_seq), "iter_n_args": len(iter_seq),
            "exact_prefix": exact_prefix, "set_prefix": set_prefix,
            "subset_anywhere": subset_anywhere,
        })
    return pd.DataFrame(rows)


def main():
    if not ROOT.exists():
        print(f"'{ROOT}' does not exist. Run this from the project root "
              f"(same folder as pipeline_val.py), or pass the graphs/ path "
              f"as an argument.")
        return

    all_dfs = []
    models = [d.name for d in ROOT.iterdir() if d.is_dir()]
    for model in sorted(models):
        model_dir = ROOT / model
        datasets = sorted({
            d.name for d in model_dir.iterdir()
            if d.is_dir() and not d.name.endswith(("_argrag_style", "_argllms_style", "_argrag_iterative_style"))
        })
        for dataset in datasets:
            df = check_dataset(model, dataset)
            if df is not None and len(df):
                all_dfs.append(df)

    if not all_dfs:
        print(f"No (adaptive, argrag_style) pairs found yet under {ROOT}")
        print("-> run pipeline_baselines_arg.py first (argrag_style is now defined "
              "as the per-page iterative, no-early-stop extraction).")
        return

    full = pd.concat(all_dfs, ignore_index=True)
    out_csv = "subset_property_check.csv"
    full.to_csv(out_csv, index=False)

    print(f"Checked {len(full)} questions across {full[['model','dataset']].drop_duplicates().shape[0]} model x dataset pairs\n")
    print(f"Exact prefix match      : {full['exact_prefix'].mean():.1%}")
    print(f"Same-set prefix match   : {full['set_prefix'].mean():.1%}  (order-robust)")
    print(f"RUC args subset-anywhere: {full['subset_anywhere'].mean():.1%}  (every RUC arg appears somewhere in the iterative graph)")

    print("\nBy model x dataset:")
    print(full.groupby(["model", "dataset"])[["exact_prefix", "set_prefix", "subset_anywhere"]].mean().round(3))

    breaks = full[~full["subset_anywhere"]]
    print(f"\n{len(breaks)} questions break even the loose subset-anywhere check. First few:")
    print(breaks.head(5)[["model", "dataset", "graph_idx", "ruc_n_args", "iter_n_args"]])
    print(f"\nFull per-question results written to {out_csv}")


if __name__ == "__main__":
    main()
