"""Remove from MultiStereoGraph every post that is in the evaluated subset (static/data/paper_subsection.csv).

Removed: each dul:Situation whose text matches (normalized) a post of the subset, or (same dataset id and text similarity >= 0.8,
to catch small text differences). A ster:involvesTarget link (statement -> target) is kept only if a remaining situation with that
target references the statement; statements left without any target are dropped. Nothing is ever added: the output is a subgraph
of the original. (A statement shared with other, kept posts keeps its links to the targets of those posts.)
Usage: python filter_graph.py <full.ttl> <paper_subsection.csv> <out.ttl>"""
import difflib, re, sys
from collections import defaultdict
import pandas as pd
from rdflib import Graph, RDF, URIRef
from rdflib.namespace import RDFS, Namespace

full, sub_csv, out = sys.argv[1:4]
norm = lambda s: re.sub(r"\s+", " ", str(s) if s == s else "").strip().lower()
S = pd.read_csv(sub_csv)
texts = {norm(t) for t in S["text"]}
by_id = defaultdict(list)
for i, t in zip(S["id"].astype(str), S["text"]):
    by_id[i].append(norm(t))

g = Graph(); g.parse(full, format="ttl")
STER = Namespace(dict(g.namespaces())["ster"]); DUL = Namespace(dict(g.namespaces())["dul"])
ref_pred = (STER.hasStereotype, STER.hasImpliedStatment)

sits = list(g.subjects(RDF.type, DUL.Situation))
def sit_id(u): return str(u).split("#")[-1]
remove = set()
for s in sits:
    labels = [norm(l) for l in g.objects(s, RDFS.label)]
    if any(l in texts for l in labels):
        remove.add(s); continue
    cands = by_id.get(sit_id(s), [])
    if cands and any(difflib.SequenceMatcher(None, l[:300], c[:300]).ratio() >= 0.8 for l in labels for c in cands):
        remove.add(s)
keep = [s for s in sits if s not in remove]

def support(situations):
    """(node, target) pairs backed by at least one of the given situations."""
    pairs = set()
    for s in situations:
        tg = set(g.objects(s, DUL.hasTarget))
        for p in ref_pred:
            for n in g.objects(s, p):
                pairs |= {(n, t) for t in tg}
    return pairs

stored_pairs = {(n, t) for n in set(g.subjects(RDF.type, STER.Stereotype)) | set(g.subjects(RDF.type, STER.ImpliedStatement))
                for t in g.objects(n, STER.involvesTarget) if isinstance(t, URIRef)}
sup_full, sup_keep = support(sits), support(keep)
print(f"situations {len(sits)} -> remove {len(remove)} keep {len(keep)} | stored (statement, target) links: {len(stored_pairs)}, "
      f"backed by a situation in the full graph: {len(stored_pairs & sup_full)}")

for s in remove:
    g.remove((s, None, None))
lost = [(n, t) for (n, t) in stored_pairs if (n, t) not in sup_keep]
for n, t in lost:
    g.remove((n, STER.involvesTarget, t))        # the link only existed because of a removed post
dropped = 0
for n in {n for n, _ in stored_pairs}:
    if not any(isinstance(t, URIRef) for t in g.objects(n, STER.involvesTarget)):
        g.remove((n, None, None)); dropped += 1   # statement without any remaining target
print(f"links removed: {len(lost)} of {len(stored_pairs)} | statement nodes dropped: {dropped}")
g.serialize(out, format="turtle")
print("written", out)
