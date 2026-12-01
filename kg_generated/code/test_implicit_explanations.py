#!/usr/bin/env python3
"""Evaluate entropy-guided KG explanation on held-out CSV rows.

The output has no source text: each row includes its stable ID, generated
explanation, entropy/confidence, depth, selected conceptual triples, and an
optional embedding similarity to the held-out implicit-meaning reference.

By default this prints a full transcript to the console for every row: the
graph-free draft, every candidate triple considered at every depth with its
0-5 usefulness score and whether it was selected, the refined explanation,
the accept/reject verdict (and why), and the final explanation and triples.
Pass --quiet for the old one-line-per-row summary instead (useful for large
batch runs where the full transcript is too much output).
"""
from __future__ import annotations
import argparse, csv, hashlib, json
from pathlib import Path
from implicit_explanation.transformers_client import TransformersClient
from implicit_explanation.ollama_client import OllamaEntropyClient
from implicit_explanation.retrieval import BertBaseRetriever, ConceptGraph
from implicit_explanation.explainer import EntropyGuidedExplainer

def existing_ids(path: Path) -> set[str]:
    if not path.exists(): return set()
    done=set()
    for line in path.read_text(encoding='utf-8').splitlines():
        try: done.add(str(json.loads(line)["id"]))
        except (ValueError,KeyError): pass
    return done

def _fmt_triple(triple) -> str:
    return f"({triple[0]}) --[{triple[1]}]--> ({triple[2]})"

def print_transcript(row_no: int, rid: str, text: str, result) -> None:
    """Print every draft, every candidate triple (with score), every
    selection/accept-reject decision, and the final explanation/triples."""
    print(f"\n{'#' * 78}\nROW {row_no}  id={rid}\n{'#' * 78}")
    print(f"INPUT TEXT: {text}")
    draft = result.steps[0]
    print(f"STEP 0 (graph-free draft)  confidence={draft['confidence']:.3f}  "
          f"normalized_entropy={draft['normalized_entropy']:.3f}")
    print(f"  targets: {draft['targets']}")
    print(f"  explanation: {draft['explanation']}")

    for round_trace in result.exploration:
        d = round_trace["depth"]
        print(f"\n  {'-' * 74}\n  STEP {d} -- {round_trace['mode']}")
        if round_trace["targets"]:
            print(f"    retrieval targets: {round_trace['targets']}")
        print(f"    explanation before this step: {round_trace['explanation_before_step']}")
        candidates = round_trace["candidate_triples"]
        scores = round_trace.get("candidate_scores", [])
        selected = round_trace["selected_triples"]
        print(f"    candidate triples ({len(candidates)}):")
        if not candidates:
            print("      (none)")
        for index, triple in enumerate(candidates):
            score = scores[index] if index < len(scores) else None
            score_str = f"score={score}/5" if score is not None else "score=?"
            marker = "  <-- SELECTED" if triple in selected else ""
            print(f"      [{index}] {_fmt_triple(triple)}  {score_str}{marker}")
        accepted = round_trace.get("accepted")
        pattern_name = round_trace.get("pattern_named")
        if pattern_name:
            print(f"    pattern named: {pattern_name!r} (licensed by fact "
                  f"{round_trace.get('pattern_supporting_fact')})")
        elif round_trace.get("pattern_naming_note"):
            # Distinguishes "the model never proposed a pattern" from "it
            # proposed one but the grounding check rejected it" -- these
            # looked identical before this field was added.
            print(f"    pattern naming: {round_trace['pattern_naming_note']}")
        if accepted is None:
            print("    (no candidates cleared the usefulness threshold -- refinement not attempted)")
        else:
            verdict = "ACCEPTED" if accepted else "REJECTED (kept prior explanation)"
            print(f"    elaboration verdict: {verdict}")
            print(f"    reason: {round_trace.get('accept_reject_reason', '')}")
            if not accepted and pattern_name:
                print("    (pattern name above was still kept -- only the further elaboration was rejected)")
        print(f"    explanation after this step: {round_trace.get('explanation_after_step')}")

    print(f"\n  {'=' * 74}")
    print(f"  FINAL EXPLANATION (depth reached {result.depth_reached}): {result.explanation}")
    print(f"  FINAL CONFIDENCE: {result.confidence:.3f}   NORMALIZED ENTROPY: {result.normalized_entropy:.3f}")
    print(f"  FINAL TRIPLES USED ({len(result.retrieved_triples)}):")
    if not result.retrieved_triples:
        print("    (none -- explanation is the graph-free draft)")
    for triple in result.retrieved_triples:
        print(f"    {_fmt_triple(triple)}")

def main() -> None:
    p=argparse.ArgumentParser(description="Held-out entropy-guided implicit explanation evaluation")
    p.add_argument("--csv", required=True); p.add_argument("--graph", required=True)
    p.add_argument("--output", default="data/implicit_test_results.jsonl")
    p.add_argument("--text-column", default="text"); p.add_argument("--id-column", default="unique_id")
    p.add_argument("--reference-column", default="text_implied")
    p.add_argument("--backend", choices=["transformers", "ollama"], default="transformers",
                    help="'transformers' (default) loads --model-id directly with Hugging Face/PyTorch. "
                         "'ollama' talks to a running Ollama server instead (e.g. --model-id gemma4:latest, "
                         "the same model build_concept_kg.py already uses) -- no separate Hugging Face "
                         "download needed, and it sidesteps Gemma 4's multimodal model class in "
                         "Transformers entirely. Requires Ollama >= 0.12.11 for logprobs support.")
    p.add_argument("--model-id", default="google/gemma-4-e4b-it",
                    help="With --backend transformers: a Hugging Face model ID or local directory. Accepts a "
                         "plain causal-LM checkpoint (e.g. Qwen2.5/Qwen3) or a multimodal/image-text-to-text "
                         "checkpoint used purely for text, which is how Gemma 4 is registered "
                         "(e.g. google/gemma-4-e4b-it, or google/gemma-4-12b-it for a stronger, "
                         "heavier model). Both load automatically; no extra flag needed.\n"
                         "With --backend ollama: an Ollama model tag (e.g. gemma4:latest).")
    p.add_argument("--ollama-host", default=None,
                    help="Only used with --backend ollama. Ollama server URL, e.g. http://localhost:11434. "
                         "Defaults to the ollama package's own default (localhost) if omitted.")
    p.add_argument("--top-logprobs", type=int, default=20,
                    help="Only used with --backend ollama. Number of candidate tokens (1-20; Ollama's own "
                         "cap) requested per step for entropy calculation.")
    p.add_argument("--device", default="auto", help="Only used with --backend transformers. auto (default), cpu, cuda, cuda:N, or mps.")
    p.add_argument("--load-in-4bit", action="store_true", help="Only used with --backend transformers. Use bitsandbytes 4-bit loading when CUDA is available.")
    p.add_argument("--max-new-tokens", type=int, default=900,
                    help="Maximum generated tokens for each model call (both backends). Raised from the "
                         "old default of 350: hybrid 'thinking' models (Qwen3, gpt-oss, ...) can spend "
                         "several hundred tokens on internal reasoning before writing the actual answer, "
                         "even with think=False requested -- if the Ollama server is too old to honor "
                         "that flag, a low cap here means the whole budget gets eaten by reasoning and "
                         "message.content comes back empty (\"generated no usable text\").")
    p.add_argument("--entropy-top-k", type=int, default=50,
                    help="Only used with --backend transformers. Restrict entropy calculation to the top-k candidate tokens per step, "
                         "normalized by log(k) instead of log(vocab_size). This is what gives the "
                         "confidence signal usable variance -- normalizing by the full vocabulary "
                         "(pass 0 to disable top-k and use the full vocabulary instead) pins "
                         "confidence near 1.0 for almost every example once vocab size is large "
                         "(e.g. Gemma 4's ~256K tokens), so retrieval depth never advances.")
    p.add_argument("--bert-model", default="bert-base-multilingual-cased")
    p.add_argument("--confidence-threshold", type=float, default=.65); p.add_argument("--top-k", type=int, default=8)
    p.add_argument("--max-depth", type=int, default=2); p.add_argument("--limit", type=int)
    p.add_argument("--exploration-log", help="JSONL trace file for explored graph facts. Defaults to OUTPUT.exploration.jsonl.")
    p.add_argument("--log-input-text", action="store_true", help="Include the original input text sent to the model in the exploration log. Off by default.")
    p.add_argument("--include-input-text", action="store_true", help="Include the original input text in the main OUTPUT JSONL file. Off by default.")
    p.add_argument("--include-reference", action="store_true", help="Store held-out reference text in output (off by default).")
    p.add_argument("--quiet", action="store_true",
                    help="Print only a one-line-per-row summary instead of the full transcript "
                         "(every draft, every candidate triple + score, every accept/reject "
                         "decision, and the final explanation/triples). Useful for large batch runs.")
    p.add_argument("--no-dedup-text", action="store_true",
                    help="By default, if two rows in this run have byte-identical input text (common in "
                         "hate-speech datasets merged from multiple annotator passes), the second row "
                         "reuses the first row's already-computed explanation instead of re-running the "
                         "model -- generation is deterministic, so this saves real time/compute with no "
                         "change in output. Pass this flag to disable that and recompute every row.")
    args=p.parse_args()
    out=Path(args.output); out.parent.mkdir(parents=True,exist_ok=True); done=existing_ids(out)
    trace_path=Path(args.exploration_log) if args.exploration_log else Path(str(out)+".exploration.jsonl")
    trace_path.parent.mkdir(parents=True,exist_ok=True)
    graph=ConceptGraph(args.graph); print(f"Loaded {len(graph.triples):,} triples and {len(graph.nodes):,} concepts.")
    retriever=BertBaseRetriever(graph,args.bert_model)
    if args.max_new_tokens < 1: p.error("--max-new-tokens must be at least 1.")
    print(f"Loading model {args.model_id!r} via backend={args.backend!r} ...")
    if args.backend == "ollama":
        client=OllamaEntropyClient(args.model_id, top_logprobs=args.top_logprobs,
                                    max_new_tokens=args.max_new_tokens, host=args.ollama_host)
        print(f"Ollama client ready (top_logprobs={args.top_logprobs}, host={args.ollama_host or 'default'}).")
    else:
        client=TransformersClient(args.model_id,args.device,args.load_in_4bit,args.max_new_tokens,
                                   entropy_top_k=(None if args.entropy_top_k == 0 else args.entropy_top_k))
        print(f"Model loaded (multimodal chat template: {client.multimodal_chat}).")
    explainer=EntropyGuidedExplainer(client,retriever,args.confidence_threshold,args.top_k,max_depth=args.max_depth)
    processed=skipped=attempted=reused=0; similarities=[]
    text_cache: dict[str,object] = {}  # exact-text -> already-computed ExplanationResult, this run only
    with open(args.csv,encoding="utf-8",newline="") as f, out.open("a",encoding="utf-8") as sink, trace_path.open("a",encoding="utf-8") as trace_sink:
        for row_no,row in enumerate(csv.DictReader(f)):
            text=(row.get(args.text_column) or "").strip(); rid=(row.get(args.id_column) or str(row_no)).strip()
            if not text or rid in done: continue
            # A test limit bounds attempted eligible rows too, so repeated
            # failures cannot accidentally scan the entire held-out split.
            if args.limit is not None and attempted >= args.limit: break
            attempted += 1
            try:
                cache_hit = (not args.no_dedup_text) and text in text_cache
                if cache_hit:
                    # Generation is deterministic (do_sample=False / temperature=0),
                    # so an identical input text always produces an identical
                    # result -- reuse it instead of paying for a full re-run.
                    result=text_cache[text]
                    reused += 1
                else:
                    result=explainer.explain(text)
                    if not args.no_dedup_text:
                        text_cache[text]=result
                reference=(row.get(args.reference_column) or "").strip()
                steps=[dict(s) for s in result.steps]
                if reference:
                    # One batched embedding call for every step's explanation plus
                    # the reference, so each step gets its own similarity score
                    # instead of only the final explanation.
                    texts=[s["explanation"] for s in steps]+[reference]
                    vectors=retriever._embed(texts)
                    sims=(vectors @ vectors[-1])[:-1]
                    for s, sim in zip(steps, sims):
                        s["reference_embedding_similarity"]=float(sim)
                    similarities.append(float(sims[-1]))
                    if args.include_reference:
                        for s in steps: s["reference_implicit_meaning"]=reference
                item={"id":rid,"steps":steps,"depth_reached":result.depth_reached}
                if args.include_input_text:
                    item["input_text"] = text
                sink.write(json.dumps(item,ensure_ascii=False)+"\n"); sink.flush(); processed+=1
                trace={"id":rid,"implicit_explanation":result.explanation,
                       "targets":result.targets,"confidence":result.confidence,
                       "normalized_entropy":result.normalized_entropy,"depth_reached":result.depth_reached,
                       "exploration":result.exploration,"reused_from_duplicate_text":cache_hit}
                if args.log_input_text:
                    trace["input_text"] = text
                trace_sink.write(json.dumps(trace,ensure_ascii=False)+"\n"); trace_sink.flush()
                if args.quiet:
                    reuse_tag = " [REUSED, duplicate text]" if cache_hit else ""
                    print(f"[{processed}] row {row_no}: confidence={result.confidence:.3f}, depth={result.depth_reached}, facts={len(result.retrieved_triples)}{reuse_tag}")
                else:
                    if cache_hit:
                        print(f"\n{'#' * 78}\nROW {row_no}  id={rid}\n{'#' * 78}")
                        print(f"INPUT TEXT: {text}")
                        print("[REUSED] Identical to an earlier row's text in this run; reusing that "
                              "result instead of re-running the model (pass --no-dedup-text to disable).")
                    else:
                        print_transcript(row_no, rid, text, result)
            except Exception as exc:
                skipped+=1; print(f"[SKIP] row {row_no}: {type(exc).__name__}: {exc}")
    report={"attempted":attempted,"processed":processed,"skipped":skipped,"reused_from_duplicate_text":reused,
            "mean_reference_embedding_similarity":sum(similarities)/len(similarities) if similarities else None,
            "output_sha256":hashlib.sha256(out.read_bytes()).hexdigest() if out.exists() else None}
    Path(str(out)+".summary.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print("\nSUMMARY",json.dumps(report))
if __name__ == "__main__": main()
