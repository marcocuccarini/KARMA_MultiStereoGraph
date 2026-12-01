"""BERT-base semantic node retrieval and bounded one-hop triple exploration."""
from __future__ import annotations
import json
from pathlib import Path
from typing import Iterable

from triple_validation import is_valid_triple

class ConceptGraph:
    def __init__(self, graph_path: str):
        data = json.loads(Path(graph_path).read_text(encoding="utf-8"))
        # Reject malformed rows (e.g. a stringified nested list/dict that
        # leaked into a subject/relation/object field) at load time, so
        # corruption can never reach retrieval, selection, or the explainer.
        self.triples = [tuple(str(x).strip() for x in row) for row in data
                        if isinstance(row, list) and len(row) == 3 and is_valid_triple(row)]
        self.nodes = sorted({x for t in self.triples for x in (t[0], t[2])})
        self.incident: dict[str, list[tuple[str,str,str]]] = {n: [] for n in self.nodes}
        for t in self.triples:
            self.incident[t[0]].append(t)
            if t[2] != t[0]: self.incident[t[2]].append(t)

    def one_hop(self, nodes: Iterable[str], limit: int) -> list[tuple[str,str,str]]:
        seen, out = set(), []
        for node in nodes:
            for t in self.incident.get(node, []):
                if t not in seen:
                    seen.add(t); out.append(t)
                    if len(out) >= limit: return out
        return out

class BertBaseRetriever:
    """Mean-pooled BERT-base embeddings. Default is multilingual for EN/IT input."""
    def __init__(self, graph: ConceptGraph, model_name: str = "bert-base-multilingual-cased", batch_size: int = 32):
        from transformers import AutoModel, AutoTokenizer
        import torch
        import numpy as np
        self.graph, self.torch, self.np = graph, torch, np
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name)
        self.model.eval()
        self.node_embeddings = self._embed(graph.nodes, batch_size)

    def _embed(self, texts: list[str], batch_size: int = 32) -> object:
        parts=[]
        with self.torch.no_grad():
            for start in range(0, len(texts), batch_size):
                tokens=self.tokenizer(texts[start:start+batch_size], padding=True, truncation=True, max_length=128, return_tensors="pt")
                hidden=self.model(**tokens).last_hidden_state
                mask=tokens["attention_mask"].unsqueeze(-1).float()
                vec=(hidden*mask).sum(1)/mask.sum(1).clamp(min=1e-9)
                vec=self.torch.nn.functional.normalize(vec,p=2,dim=1)
                parts.append(vec.cpu().numpy())
        return self.np.vstack(parts)

    def retrieve_nodes(self, query: str, top_k: int) -> list[tuple[str,float]]:
        q=self._embed([query])[0]
        scores=self.node_embeddings @ q
        order=self.np.argsort(-scores)[:top_k]
        return [(self.graph.nodes[int(i)], float(scores[int(i)])) for i in order]

    @staticmethod
    def _render_triple(triple: tuple[str, str, str]) -> str:
        subject, relation, obj = triple
        return f"{subject} {relation} {obj}"

    def rerank_triples(self, query: str, candidates: list[tuple[str, str, str]], top_k: int) -> list[tuple[str, str, str]]:
        """Rank candidate FACTS (not just their nodes) against the query.

        ``retrieve_nodes`` + ``ConceptGraph.one_hop`` finds nodes near the
        query and then returns *every* edge incident to those nodes, which
        can pull in facts that only share a similar node but are not
        themselves relevant to the query. This reranks the actual candidate
        triples by embedding similarity to the query, so an irrelevant edge
        off an otherwise-relevant node is dropped before it ever reaches the
        LLM selection step.
        """
        if not candidates:
            return []
        q = self._embed([query])[0]
        rendered = [self._render_triple(t) for t in candidates]
        embeddings = self._embed(rendered)
        scores = embeddings @ q
        order = self.np.argsort(-scores)[:top_k]
        return [candidates[int(i)] for i in order]
