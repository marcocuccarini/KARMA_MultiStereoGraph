"""
Compute accuracy restricted to questions where a graph was actually built
(i.e. at least one argument node was extracted), across RUC-QA graphs AND
the ArgRAG-style / Arg-LLM-style baseline graphs.

Each split_datasets/<dataset>_test.json entry carries TWO parallel hypothesis
phrasings for every choice:
  - "choices": {choice_text: "{question}? {choice}"}          (RUC-QA's own template)
  - "facts":   {choice_text: naturally reformulated sentence}  (used by the
               ArgRAG-style / Arg-LLM-style baselines' answer-reformulation step)

Matching a graph's hypothesis-node text to gold is therefore a simple exact
lookup against the union of both fields — no fuzzy matching needed.

Usage:
    python eval_built_only.py /path/to/project_root
"""

import json
import re
import sys
from pathlib import Path
from collections import defaultdict

STYLE_SUFFIXES = ["_argrag_style", "_argllms_style"]


def base_dataset_name(dataset_folder: str) -> str:
    for suf in STYLE_SUFFIXES:
        if dataset_folder.endswith(suf):
            return dataset_folder[: -len(suf)]
    return dataset_folder


def load_gold_entries(split_datasets_dir: Path, dataset_folder: str):
    """List of dicts: {"gold": answerKey, "choices": {...}, "facts": {...}}"""
    base = base_dataset_name(dataset_folder)
    path = split_datasets_dir / f"{base}_test.json"
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return [
        {
            "gold": item.get("answerKey"),
            "choices": item.get("choices", {}),
            "facts": item.get("facts", {}),
        }
        for item in data
    ]


def build_exact_index(entries):
    """hyp_text -> list of (entry, which_field) candidates.
    A list (not a single value) because some datasets (notably QASC) reuse
    the same distractor answer text across many different questions, so a
    given hyp_text string is not globally unique to one entry."""
    idx = defaultdict(list)
    for entry in entries:
        for hyp_text in entry["choices"].values():
            idx[hyp_text].append((entry, "choices"))
        for hyp_text in entry.get("facts", {}).values():
            idx[hyp_text].append((entry, "facts"))
    return idx


def match_graph_to_entry(hyp_texts, exact_index):
    """Find the entry (and field: 'choices' or 'facts') that is a candidate
    for EVERY hypothesis text in the graph, i.e. the intersection of each
    text's candidate entries. Needed because individual hyp_text strings can
    be shared across multiple dataset entries (e.g. reused QASC distractors),
    so a per-text lookup alone isn't enough to identify the right question."""
    if not hyp_texts:
        return None, None

    candidate_sets = []
    for t in hyp_texts:
        candidates = {(id(e), f) for e, f in exact_index.get(t, [])}
        if not candidates:
            return None, None  # this hypothesis text isn't in the dataset at all
        candidate_sets.append(candidates)

    common = candidate_sets[0]
    for s in candidate_sets[1:]:
        common &= s
        if not common:
            return None, None

    if len(common) != 1:
        return None, None  # ambiguous (shouldn't normally happen once fully intersected)

    target_id, field = next(iter(common))
    for e, f in exact_index[hyp_texts[0]]:
        if id(e) == target_id and f == field:
            return e, field
    return None, None


def predicted_choice(graph: dict, field_dict: dict):
    """field_dict is entry['choices'] or entry['facts'] depending on which
    template this graph used; returns the choice_text of the hypothesis node
    with the highest strength."""
    hyp_nodes = {k: v for k, v in graph.get("nodes", {}).items() if v.get("type") == "hypothesis"}
    if not hyp_nodes:
        return None
    best_id, best_strength = None, -1.0
    for hid, node in sorted(hyp_nodes.items()):
        s = node.get("strength", 0.0)
        if s > best_strength:
            best_strength, best_id = s, hid
    best_text = hyp_nodes[best_id].get("text", "")

    for choice_text, hyp_text in field_dict.items():
        if hyp_text == best_text:
            return choice_text
    return None


def evaluate_folder(graph_dir: Path, entries):
    exact_index = build_exact_index(entries)

    graph_files = sorted(
        graph_dir.glob("graph_*.json"),
        key=lambda p: int(re.search(r"graph_(\d+)", p.name).group(1)),
    )

    total = built = failed = correct_overall = correct_built_only = 0
    unmatched = 0

    for gf in graph_files:
        try:
            with open(gf, "r", encoding="utf-8") as f:
                graph = json.load(f)
        except (json.JSONDecodeError, OSError):
            continue

        hyp_nodes = [v for v in graph.get("nodes", {}).values() if v.get("type") == "hypothesis"]
        if not hyp_nodes:
            continue
        hyp_texts = [h.get("text", "") for h in hyp_nodes]

        entry, field = match_graph_to_entry(hyp_texts, exact_index)
        if entry is None:
            unmatched += 1
            continue

        gold = entry["gold"]
        field_dict = entry[field]

        total += 1
        n_args = sum(1 for n in graph.get("nodes", {}).values() if n.get("type") == "argument")
        graph_built = n_args > 0
        built += graph_built
        failed += not graph_built

        pred = predicted_choice(graph, field_dict)
        if pred is None:
            continue
        if pred == gold:
            correct_overall += 1
            if graph_built:
                correct_built_only += 1

    return {
        "total": total, "built": built, "failed": failed, "unmatched": unmatched,
        "acc_overall": correct_overall / total if total else 0.0,
        "acc_built_only": correct_built_only / built if built else 0.0,
    }


def main(project_root: str):
    root = Path(project_root)
    graphs_root = root / "graphs"
    split_dir = root / "split_datasets"

    header = (f"{'Model':<16} {'Dataset (config)':<30} {'Total':>6} {'Built':>6} "
              f"{'Failed':>7} {'Unmatch':>8} {'Acc(all)':>9} {'Acc(built-only)':>16}")
    print(header)
    print("-" * len(header))

    for model_dir in sorted(p for p in graphs_root.iterdir() if p.is_dir()):
        for dataset_dir in sorted(p for p in model_dir.iterdir() if p.is_dir()):
            entries = load_gold_entries(split_dir, dataset_dir.name)
            if entries is None:
                print(f"{model_dir.name:<16} {dataset_dir.name:<30}  [no matching gold file]")
                continue
            s = evaluate_folder(dataset_dir, entries)
            print(f"{model_dir.name:<16} {dataset_dir.name:<30} {s['total']:>6} {s['built']:>6} "
                  f"{s['failed']:>7} {s['unmatched']:>8} {s['acc_overall']*100:>8.2f}% "
                  f"{s['acc_built_only']*100:>15.2f}%")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python eval_built_only.py /path/to/project_root")
        sys.exit(1)
    main(sys.argv[1])
