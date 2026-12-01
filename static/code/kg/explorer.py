"""KGExplorer - Interface used by pipeline/iterative.py:
    get_triples_for_architect_query({"target_map": {"wikidata": t, "conceptnet": t, "local": t}, "context_entity": {}}, sources)
returns a list of {"subject","predicate","object","source"} with at most TOP_N_PER_SOURCE (15) triples per source.
Local source: MultiStereoGraph, 'has stereotype' triples of the node whose key EXACTLY matches the term or one of its
variants (checked against the stored results: this reproduces 94% of the local triples selected in the original runs;
substring matching reproduced only 48%)."""
from collections import defaultdict
from config import TOP_N_PER_SOURCE
from utils.normalization import term_variants

_norm = lambda k: k.replace("_", " ").strip().lower()

class KGExplorer:
    def __init__(self, wikidata_client, conceptnet_client, local_graph, top_n=TOP_N_PER_SOURCE):
        self.wikidata, self.conceptnet, self.local_graph, self.top_n = wikidata_client, conceptnet_client, local_graph, top_n
        self._keys = defaultdict(list)
        for k in local_graph.index: self._keys[_norm(k)].append(k)

    @staticmethod
    def _pack(triples, source):
        return [{"subject": t[0], "predicate": t[1], "object": t[2], "source": source} for t in triples]

    def local_triples(self, term):
        out, seen = [], set()
        for v in term_variants(term):
            for k in self._keys.get(_norm(v), []):
                for t in self.local_graph.index[k]:
                    t = tuple(t)
                    if len(t) == 3 and t[1] == "has stereotype" and t not in seen:
                        seen.add(t); out.append(t)
        return out

    def get_triples_for_architect_query(self, arch_json, sources):
        packet = (arch_json or {}).get("target_map", {}) or {}
        out = []
        if "wikidata" in sources and packet.get("wikidata"):
            out += self._pack(self.wikidata.get_triples(packet["wikidata"])[: self.top_n], "wikidata")
        if "conceptnet" in sources and packet.get("conceptnet"):
            out += self._pack(self.conceptnet.get_triples(packet["conceptnet"])[: self.top_n], "conceptnet")
        if "local" in sources and packet.get("local"):
            out += self._pack(self.local_triples(packet["local"])[: self.top_n], "local")
        return out
