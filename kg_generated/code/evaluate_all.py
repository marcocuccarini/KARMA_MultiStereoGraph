"""Unified evaluation of KG-generated (new) and KG-static (old) outputs on the SAME rows.

Reference-based metrics (against the gold implied statements of dataset_split_test.csv,
multi-reference = best match over the row's gold statements):
    SBERT cosine, BERTScore (P/R/F1), BLEU (sacreBLEU, sentence level), ROUGE-1/2/L (F1)
plus, if present, the GPT-4o LLM-judge score (0-3) from <label>_<dataset>_LLM_eval.csv.

For every method, selection strategies (each method with its OWN confidence field):
    draft_only   step 0 (text only, no KG)
    threshold    first step with confidence >= T (default 0.90), else deepest  [paper's tau]
    deepest      last step reached
    entropy_incremental  go deeper only while the entropy-based confidence keeps rising (deployable, no judge)
    incremental  go deeper only while the LLM-judge score keeps rising (needs the
                 <label>_<dataset>_LLM_eval.csv of that method; skipped if absent)

Usage (from the folder that contains the results):
    py evaluate_all.py ^
        --method KG-generated=..\\KARMA_improved\\data\\results ^
        --method KG-static=data\\results_static ^
        --method KG-static-conceptnet=data\\results_static_conceptnet ^
        --gold data\\dataset_split_test.csv --output data\\evaluation_all.csv
    py evaluate_all.py ... --metrics bleu rouge          # fast, no model download
    py evaluate_all.py ... --limit 50                      # quick test

Significance: paired bootstrap CI + sign-flip permutation test (Holm-corrected) for every strategy vs its own
draft and for method vs method, written to <output>_significance.csv (--no-significance to skip,
--compare 'KG-generated:incremental,KG-static:threshold' for a specific pair).

Only ids present in ALL methods (for the same model and dataset) are scored, so the
comparison is on identical rows (disable with --no-common-ids).
"""
from __future__ import annotations

import argparse
import ast
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path

ALL_METRICS = ["sbert", "bertscore", "bleu", "rouge"]
IT_DATASETS = {"test_open_stereotypes_corpusoriginal", "test_dataset_women_implied"}


def parse_refs(raw: str) -> list[str]:
    raw = (raw or "").strip()
    if not raw:
        return []
    if raw.startswith("["):
        try:
            return [str(x).strip() for x in ast.literal_eval(raw) if str(x).strip()]
        except (ValueError, SyntaxError):
            pass
    return [raw]


def load_gold(path: Path) -> dict[str, list[str]]:
    with path.open(encoding="utf-8", newline="") as f:
        return {r["unique_id"].strip(): parse_refs(r.get("text_implied", "")) for r in csv.DictReader(f)}


def load_results(path: Path) -> dict[str, list[dict]]:
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                r = json.loads(line)
            except ValueError:
                continue
            out[str(r["id"])] = sorted(r.get("steps") or [], key=lambda s: s.get("depth", 0))
    return out


def load_judge(path: Path) -> dict[tuple[str, int], int]:
    out = {}
    if path.exists():
        with path.open(encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                try:
                    out[(r["id"], int(r["step"]))] = int(r["groundedness_score"])
                except (KeyError, ValueError):
                    pass
    return out


STRATEGIES = ("draft_only", "threshold", "deepest", "incremental", "entropy_incremental")


def pick(steps: list[dict], strategy: str, tau: float, judge: dict | None = None, rid: str | None = None) -> dict:
    """draft_only | deepest | threshold (first step with confidence >= tau, else deepest) |
    incremental (go deeper only while the LLM-judge score keeps rising; needs `judge`,
    the {(id, depth): score} dict of <label>_<dataset>_LLM_eval.csv; same rule as analyze_thresholds.py)."""
    if strategy == "draft_only":
        return steps[0]
    if strategy == "deepest":
        return steps[-1]
    if strategy == "entropy_incremental":
        # deployable: go deeper only while the entropy-based confidence strictly rises (no judge involved)
        chosen = steps[0]
        for nxt in steps[1:]:
            if (nxt.get("confidence") or 0.0) <= (chosen.get("confidence") or 0.0):
                break
            chosen = nxt
        return chosen
    if strategy == "incremental":
        chosen = steps[0]
        best = (judge or {}).get((rid, chosen.get("depth", 0)))
        if best is None:
            return chosen
        for nxt in steps[1:]:
            sc = judge.get((rid, nxt.get("depth", 0)))
            if sc is None or sc <= best:
                break
            chosen, best = nxt, sc
        return chosen
    for s in steps:
        if (s.get("confidence") or 0.0) >= tau:
            return s
    return steps[-1]


# ---------------------------------------------------------------- metrics
class Metrics:
    def __init__(self, wanted, sbert_model, bert_model, device):
        self.wanted, self.device = set(wanted), device
        self.sbert_model, self.bert_model = sbert_model, bert_model
        self._sbert = self._bert = self._rouge = None

    def _get_sbert(self):
        if self._sbert is None:
            from sentence_transformers import SentenceTransformer
            self._sbert = SentenceTransformer(self.sbert_model, device=self.device)
        return self._sbert

    def _get_bert(self):
        if self._bert is None:
            from bert_score import BERTScorer
            self._bert = BERTScorer(model_type=self.bert_model, num_layers=None, lang=None, device=self.device)
        return self._bert

    def _get_rouge(self, lang):
        from rouge_score import rouge_scorer
        if self._rouge is None:
            self._rouge = {}
        if lang not in self._rouge:
            self._rouge[lang] = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=(lang == "en"))
        return self._rouge[lang]

    def score(self, pairs: list[tuple[str, list[str], str]]) -> list[dict]:
        """pairs: (hypothesis, [references], lang) -> one dict of metrics per pair (best over refs)."""
        out = [dict() for _ in pairs]
        flat = [(i, h, r) for i, (h, refs, _) in enumerate(pairs) for r in refs]
        if "bleu" in self.wanted:
            import sacrebleu
            for i, h, r in flat:
                v = sacrebleu.sentence_bleu(h, [r]).score / 100.0
                out[i]["bleu"] = max(out[i].get("bleu", 0.0), v)
        if "rouge" in self.wanted:
            for i, h, r in flat:
                sc = self._get_rouge(pairs[i][2]).score(r, h)
                for k, name in (("rouge1", "rouge1"), ("rouge2", "rouge2"), ("rougeL", "rougeL")):
                    out[i][name] = max(out[i].get(name, 0.0), sc[k].fmeasure)
        if "sbert" in self.wanted and flat:
            m = self._get_sbert()
            hs = m.encode([h for _, h, _ in flat], normalize_embeddings=True, batch_size=64, show_progress_bar=False)
            rs = m.encode([r for _, _, r in flat], normalize_embeddings=True, batch_size=64, show_progress_bar=False)
            for (i, _, _), a, b in zip(flat, hs, rs):
                out[i]["sbert"] = max(out[i].get("sbert", -1.0), float((a * b).sum()))
        if "bertscore" in self.wanted and flat:
            P, R, F = self._get_bert().score([h for _, h, _ in flat], [r for _, _, r in flat], batch_size=32)
            for (i, _, _), p, r_, f in zip(flat, P.tolist(), R.tolist(), F.tolist()):
                if f >= out[i].get("bertscore_f1", -1.0):
                    out[i].update(bertscore_p=p, bertscore_r=r_, bertscore_f1=f)
        return out


# ----------------------------------------------------------------------------------------------
# Statistical significance: paired tests on the SAME rows
# ----------------------------------------------------------------------------------------------
def paired_test(a: list[float], b: list[float], n_boot: int = 10000, seed: int = 0) -> dict:
    """a, b: scores of two systems on the same rows. Returns mean diff (a-b), 95% bootstrap CI, two-sided
    paired sign-flip permutation p-value (tests mean difference = 0), Wilcoxon p (if scipy) and Cohen's dz."""
    import numpy as np
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    n = len(d)
    out = {"n": n, "mean_a": float(np.mean(a)), "mean_b": float(np.mean(b)), "diff": float(d.mean())}
    if n < 2:
        return {**out, "ci_lo": None, "ci_hi": None, "p_perm": None, "p_t": None, "p_wilcoxon": None, "cohen_dz": None}
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot)
    for k in range(0, n_boot, 1000):  # chunked to keep memory low on large n
        m = min(1000, n_boot - k)
        boots[k:k + m] = d[rng.integers(0, n, size=(m, n))].mean(axis=1)
    out["ci_lo"], out["ci_hi"] = (float(x) for x in np.percentile(boots, [2.5, 97.5]))
    obs = abs(d.mean())
    ge = 0
    for k in range(0, n_boot, 1000):
        m = min(1000, n_boot - k)
        signs = rng.choice((-1.0, 1.0), size=(m, n))
        ge += int((np.abs((signs * d).mean(axis=1)) >= obs - 1e-12).sum())
    out["p_perm"] = (ge + 1) / (n_boot + 1)
    out["p_wilcoxon"] = None
    if np.any(d != 0):
        try:
            from scipy.stats import wilcoxon
            out["p_wilcoxon"] = float(wilcoxon(d[d != 0]).pvalue)
        except Exception:
            pass
    sd = d.std(ddof=1)
    # parametric paired t-test (accurate for tiny p-values, where a permutation test is limited by n_boot)
    if sd > 0:
        tstat = d.mean() / (sd / np.sqrt(n))
        try:
            from scipy.stats import t as _t
            out["p_t"] = float(2 * _t.sf(abs(tstat), n - 1))
        except Exception:
            import math
            out["p_t"] = math.erfc(abs(tstat) / math.sqrt(2))
    else:
        out["p_t"] = 1.0 if d.mean() == 0 else 0.0
    out["cohen_dz"] = float(d.mean() / sd) if sd > 0 else None
    return out


def holm(pvals: list[float | None]) -> list[float | None]:
    idx = [i for i, p in enumerate(pvals) if p is not None]
    order = sorted(idx, key=lambda i: pvals[i])
    adj, run = [None] * len(pvals), 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (len(order) - r) * pvals[i]))
        adj[i] = run
    return adj


def significance(rows: list[dict], cols: list[str], compare: list[str], out: Path, n_boot: int) -> None:
    """Paired comparisons (per language+model, and per model+dataset):
       (1) every method's strategy vs ITS OWN draft_only  -> does exploration help?
       (2) method vs method at the same strategy           -> KG-generated vs KG-static
       (3) any custom pair given with --compare 'M1:strategy,M2:strategy'
    p-values: paired t-test (main), sign-flip permutation and Wilcoxon (robustness); Holm correction within each
    (scope, metric) family. NB: strategy 'incremental' picks steps with the LLM judge, so 'incremental vs draft'
    on the judge score is positive by construction -- read it on the reference-based metrics and human eval."""
    by = defaultdict(dict)  # (scope, metric-group key) -> {(method,strategy): {id: row}}
    for r in rows:
        for scope in (("lang", r["lang"], r["model"]), ("dataset", r["dataset"], r["model"])):
            by[scope].setdefault((r["method"], r["strategy"]), {})[(r["dataset"], r["id"])] = r
    methods = sorted({r["method"] for r in rows})
    strategies = sorted({r["strategy"] for r in rows})
    pairs = []
    for m in methods:
        for st in strategies:
            if st != "draft_only":
                pairs.append(((m, st), (m, "draft_only"), "strategy vs own draft"))
    for st in strategies:
        for i, m1 in enumerate(methods):
            for m2 in methods[i + 1:]:
                pairs.append(((m1, st), (m2, st), "method vs method"))
    for c in compare:
        left, _, right = c.partition(",")
        (m1, _, s1), (m2, _, s2) = left.partition(":"), right.partition(":")
        pairs.append(((m1.strip(), s1.strip()), (m2.strip(), s2.strip()), "custom"))
    res = []
    for scope, groups in sorted(by.items()):
        for A, B, kind in pairs:
            if A not in groups or B not in groups:
                continue
            common = sorted(set(groups[A]) & set(groups[B]))
            for c in cols:
                xs = [(groups[A][k].get(c), groups[B][k].get(c)) for k in common]
                xs = [(a, b) for a, b in xs if a is not None and b is not None]
                if len(xs) < 5:
                    continue
                t = paired_test([a for a, _ in xs], [b for _, b in xs], n_boot)
                res.append({"scope": scope[0], "group": scope[1], "model": scope[2], "kind": kind,
                            "A": f"{A[0]}/{A[1]}", "B": f"{B[0]}/{B[1]}", "metric": c, **t})
    for scope_name in ("lang", "dataset"):  # Holm per (scope, metric) family, on the paired t-test p-values
        for c in cols:
            ix = [i for i, r in enumerate(res) if r["metric"] == c and r["scope"] == scope_name]
            for i, p in zip(ix, holm([res[i]["p_t"] for i in ix])):
                res[i]["p_holm"] = p
    for r in res:
        p = r.get("p_holm")
        r["sig"] = "" if p is None else "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "ns"
    if not res:
        print("\n[significance] nothing to compare (need >= 5 shared rows per pair).")
        return
    fields = ["scope", "group", "model", "kind", "A", "B", "metric", "n", "mean_a", "mean_b", "diff", "ci_lo", "ci_hi",
              "p_t", "p_perm", "p_wilcoxon", "p_holm", "sig", "cohen_dz"]
    sp = out.with_name(out.stem + "_significance.csv")
    with sp.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(res)
    keymetrics = [c for c in ("bertscore_f1", "sbert", "rougeL", "bleu", "llm_judge") if c in cols]
    print("\nSignificance (paired; diff = A - B; 95% bootstrap CI; p = paired t-test, Holm-adjusted; "
          "* p<.05 ** p<.01 *** p<.001 ns = not significant)")
    print(f"{'lang/model':<28} {'A':<30} {'B':<30} {'metric':<13} {'n':>5} {'diff':>8} {'95% CI':>19} {'p_holm':>8}")
    for r in res:
        if r["scope"] == "lang" and r["metric"] in keymetrics:
            ci = f"[{r['ci_lo']:+.3f},{r['ci_hi']:+.3f}]" if r["ci_lo"] is not None else "-"
            ph = f"{r['p_holm']:.4f}" if r.get("p_holm") is not None else "-"
            print(f"{(r['group'] + '/' + r['model']):<28} {r['A']:<30} {r['B']:<30} {r['metric']:<13} {r['n']:>5} "
                  f"{r['diff']:>+8.3f} {ci:>19} {ph:>8} {r['sig']}")
    print("NB: 'incremental' selects steps with the judge itself, so incremental vs draft on Judge is optimistic by design.")
    print(f"\nAll tests (incl. per dataset, Wilcoxon, Cohen's dz) -> {sp}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--method", action="append", required=True, metavar="NAME=DIR")
    ap.add_argument("--gold", default="../../static/data/paper_subsection.csv")
    ap.add_argument("--metrics", nargs="+", choices=ALL_METRICS, default=ALL_METRICS)
    ap.add_argument("--tau", type=float, default=0.90)
    ap.add_argument("--sbert-model", default="paraphrase-multilingual-MiniLM-L12-v2")
    ap.add_argument("--bert-model", default="bert-base-multilingual-cased",
                    help="one multilingual model for EN and IT so scores are comparable")
    ap.add_argument("--device", default=None)
    ap.add_argument("--no-common-ids", action="store_true")
    ap.add_argument("--limit", type=int, default=None, help="max rows per (model, dataset), for tests")
    ap.add_argument("--output", default="data/evaluation_all.csv")
    ap.add_argument("--no-significance", action="store_true", help="skip the paired significance tests")
    ap.add_argument("--compare", action="append", default=[], metavar="M1:STRATEGY,M2:STRATEGY",
                    help="extra paired comparison, e.g. KG-generated:incremental,KG-static:threshold (repeatable)")
    ap.add_argument("--bootstrap", type=int, default=10000, help="resamples for CI / permutation test")
    args = ap.parse_args()

    device = args.device
    if device is None:
        try:
            import torch
            device = "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            device = "cpu"
    methods = {}
    for m in args.method:
        name, _, d = m.partition("=")
        methods[name.strip()] = Path(d.strip())
    gold = load_gold(Path(args.gold))
    metrics = Metrics(args.metrics, args.sbert_model, args.bert_model, device)

    # (model, dataset) -> method -> {id: steps}
    combos: dict[tuple[str, str], dict[str, dict]] = defaultdict(dict)
    judges: dict[tuple[str, str, str], dict] = {}
    for name, d in methods.items():
        for f in sorted(d.glob("*.jsonl")):
            if f.name.endswith((".failed.jsonl", ".exploration.jsonl")):
                continue
            stem = f.stem
            model, _, dataset = stem.partition("_test_")
            if not dataset:
                continue
            dataset = "test_" + dataset
            combos[(model, dataset)][name] = load_results(f)
            judges[(name, model, dataset)] = load_judge(d / f"{stem}_LLM_eval.csv")

    rows = []
    for (model, dataset), by_method in sorted(combos.items()):
        if len(by_method) < len(methods) and not args.no_common_ids:
            missing = sorted(set(methods) - set(by_method))
            print(f"[WARN] {model} / {dataset}: missing method(s) {missing} -> skipped")
            continue
        ids = set.intersection(*[set(v) for v in by_method.values()]) if not args.no_common_ids else None
        lang = "it" if dataset in IT_DATASETS else "en"
        for name, res in by_method.items():
            use = sorted(ids if ids is not None else res)
            use = [i for i in use if gold.get(i)]
            if args.limit:
                use = use[:args.limit]
            jd = judges[(name, model, dataset)]
            for strategy in STRATEGIES:
                if strategy == "incremental" and not jd:
                    continue  # needs the LLM-judge scores of this method (run judge_all.py first)
                chosen = {i: pick(res[i], strategy, args.tau, jd, i) for i in use if res[i]}
                texts = [(i, c.get("explanation", "") or "") for i, c in chosen.items()]
                scored = metrics.score([(t, gold[i], lang) for i, t in texts])
                for (i, _), sc in zip(texts, scored):
                    rows.append({"method": name, "model": model, "dataset": dataset, "lang": lang,
                                 "strategy": strategy, "id": i, "depth": chosen[i].get("depth", 0),
                                 "llm_judge": jd.get((i, chosen[i].get("depth", 0))), **sc})
            print(f"  scored {name} / {model} / {dataset}: {len(use)} rows")

    if not rows:
        raise SystemExit("Nothing to evaluate -- check --method directories and file names.")
    cols = sorted({k for r in rows for k in r if k not in
                   ("method", "model", "dataset", "lang", "strategy", "id", "depth")})
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["method", "model", "dataset", "lang", "strategy", "id", "depth", *cols])
        w.writeheader()
        w.writerows(rows)

    # summary: mean per (lang, model, method, strategy)
    groups = defaultdict(list)
    for r in rows:
        groups[(r["lang"], r["model"], r["method"], r["strategy"])].append(r)
    short = {"bertscore_f1": "BS-F1", "bertscore_p": "BS-P", "bertscore_r": "BS-R", "sbert": "SBERT", "bleu": "BLEU",
             "rouge1": "R1", "rouge2": "R2", "rougeL": "RL", "llm_judge": "Judge"}
    head = ["lang", "model", "method", "strategy", "n"] + [short.get(c, c) for c in cols]
    print("\n" + " | ".join(f"{h:>10}" for h in head))
    summary = []
    for key in sorted(groups):
        g = groups[key]
        vals = []
        for c in cols:
            xs = [r[c] for r in g if r.get(c) is not None]
            vals.append(statistics.fmean(xs) if xs else None)
        summary.append((*key, len(g), *vals))
        print(" | ".join(f"{v:>10.3f}" if isinstance(v, float) else f"{str(v):>10}" if v is not None else f"{'-':>10}"
                         for v in (*key, len(g), *vals)))
    sp = out.with_name(out.stem + "_summary.csv")
    with sp.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(head)
        w.writerows(summary)
    print(f"\nPer-row scores -> {out}\nSummary        -> {sp}")
    if not args.no_significance:
        significance(rows, cols, args.compare, out, args.bootstrap)


if __name__ == "__main__":
    main()
