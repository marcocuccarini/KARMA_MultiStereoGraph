"""
Compute general structural statistics for RUC-QA argumentation graphs,
aggregated per <model>/<dataset_folder>:

  - nodes: total, hypotheses, arguments (avg per graph)
  - edges: total, support, attack (avg per graph, + support/attack ratio)
  - depth: average and max longest-path length (in edges) from any leaf
           argument node to any hypothesis node (chains via argument->argument
           edges count as depth > 1; a direct argument->hypothesis edge is
           depth 1; a hypothesis with no incoming support/attack has depth 0)
  - strength: average hypothesis strength, average winning-hypothesis
              strength, average margin between top-2 hypotheses,
              average argument strength

Usage:
    python graph_stats.py /path/to/graphs
"""

import json
import sys
from pathlib import Path
from collections import defaultdict, deque


def compute_depths(nodes: dict, edges: list) -> dict:
    """For each hypothesis node, compute the longest path (in edges) reaching
    it from any leaf argument (an argument node with no incoming edges).
    Returns {hyp_id: longest_path_length}. Uses longest-path-in-DAG via
    memoized DFS; assumes the graph is acyclic (arguments/hypotheses don't
    cycle back), which holds for this pipeline's construction."""
    incoming = defaultdict(list)  # target -> [source, ...]
    for e in edges:
        incoming[e["target"]].append(e["source"])

    memo = {}

    def longest_path_to(node_id, visiting=None):
        if node_id in memo:
            return memo[node_id]
        if visiting is None:
            visiting = set()
        if node_id in visiting:
            return 0  # cycle guard, shouldn't normally trigger
        visiting = visiting | {node_id}

        preds = incoming.get(node_id, [])
        if not preds:
            memo[node_id] = 0
            return 0

        best = 1 + max(longest_path_to(p, visiting) for p in preds)
        memo[node_id] = best
        return best

    return {
        nid: longest_path_to(nid)
        for nid, node in nodes.items()
        if node.get("type") == "hypothesis"
    }


def analyze_graph(graph: dict) -> dict:
    nodes = graph.get("nodes", {})
    edges = graph.get("edges", [])

    hyp_nodes = {k: v for k, v in nodes.items() if v.get("type") == "hypothesis"}
    arg_nodes = {k: v for k, v in nodes.items() if v.get("type") == "argument"}

    n_support = sum(1 for e in edges if e.get("relation") == "support")
    n_attack = sum(1 for e in edges if e.get("relation") == "attack")

    hyp_strengths = sorted((v.get("strength", 0.0) for v in hyp_nodes.values()), reverse=True)
    winner_strength = hyp_strengths[0] if hyp_strengths else None
    margin = (hyp_strengths[0] - hyp_strengths[1]) if len(hyp_strengths) >= 2 else None
    avg_hyp_strength = sum(hyp_strengths) / len(hyp_strengths) if hyp_strengths else None

    arg_strengths = [v.get("strength", 0.0) for v in arg_nodes.values()]
    avg_arg_strength = sum(arg_strengths) / len(arg_strengths) if arg_strengths else None

    depths = compute_depths(nodes, edges)
    max_depth = max(depths.values()) if depths else 0
    avg_depth_over_hyps = sum(depths.values()) / len(depths) if depths else 0.0

    return {
        "n_nodes": len(nodes),
        "n_hypotheses": len(hyp_nodes),
        "n_arguments": len(arg_nodes),
        "n_edges": len(edges),
        "n_support": n_support,
        "n_attack": n_attack,
        "winner_strength": winner_strength,
        "margin": margin,
        "avg_hyp_strength": avg_hyp_strength,
        "avg_arg_strength": avg_arg_strength,
        "max_depth": max_depth,
        "avg_depth_over_hyps": avg_depth_over_hyps,
    }


def safe_mean(values):
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None


def fmt(x, width=8, prec=2):
    return f"{x:>{width}.{prec}f}" if x is not None else f"{'--':>{width}}"


def main(graphs_root: str):
    root = Path(graphs_root)
    if not root.is_dir():
        print(f"Not a directory: {root}")
        sys.exit(1)

    # per_group[(model, dataset)] = list of per-graph stat dicts
    per_group: dict[tuple, list] = defaultdict(list)
    skipped = 0

    for model_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        for dataset_dir in sorted(p for p in model_dir.iterdir() if p.is_dir()):
            for graph_file in sorted(dataset_dir.glob("graph_*.json")):
                try:
                    with open(graph_file, "r", encoding="utf-8") as f:
                        graph = json.load(f)
                except (json.JSONDecodeError, OSError):
                    skipped += 1
                    continue
                per_group[(model_dir.name, dataset_dir.name)].append(analyze_graph(graph))

    header = (
        f"{'Model':<16} {'Dataset':<28} {'#G':>4} "
        f"{'AvgNodes':>9} {'AvgArgs':>8} {'AvgEdges':>9} "
        f"{'Sup:Att':>8} {'AvgDepth':>9} {'MaxDepth':>9} "
        f"{'WinStr':>8} {'Margin':>8} {'AvgHypStr':>10} {'AvgArgStr':>10}"
    )
    print(header)
    print("-" * len(header))

    for (model, dataset), stats_list in per_group.items():
        n = len(stats_list)
        avg_nodes = safe_mean([s["n_nodes"] for s in stats_list])
        avg_args = safe_mean([s["n_arguments"] for s in stats_list])
        avg_edges = safe_mean([s["n_edges"] for s in stats_list])
        total_support = sum(s["n_support"] for s in stats_list)
        total_attack = sum(s["n_attack"] for s in stats_list)
        sup_att_ratio = f"{total_support}:{total_attack}"
        avg_depth = safe_mean([s["avg_depth_over_hyps"] for s in stats_list])
        max_depth = max((s["max_depth"] for s in stats_list), default=0)
        avg_winner = safe_mean([s["winner_strength"] for s in stats_list])
        avg_margin = safe_mean([s["margin"] for s in stats_list])
        avg_hyp_str = safe_mean([s["avg_hyp_strength"] for s in stats_list])
        avg_arg_str = safe_mean([s["avg_arg_strength"] for s in stats_list])

        print(
            f"{model:<16} {dataset:<28} {n:>4} "
            f"{fmt(avg_nodes,9)} {fmt(avg_args,8)} {fmt(avg_edges,9)} "
            f"{sup_att_ratio:>8} {fmt(avg_depth,9)} {max_depth:>9} "
            f"{fmt(avg_winner,8)} {fmt(avg_margin,8)} {fmt(avg_hyp_str,10)} {fmt(avg_arg_str,10)}"
        )

    if skipped:
        print(f"\n(Skipped {skipped} unreadable/malformed graph files)")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python graph_stats.py /path/to/graphs")
        sys.exit(1)
    main(sys.argv[1])
