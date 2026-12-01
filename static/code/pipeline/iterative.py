"""KARMA iterative pipeline, as described in the paper (Section "The KARMA Approach" and Appendix "Prompt Templates").

Step 0   text-only hypothesis (Prompt 1). If its confidence reaches tau the prediction is accepted and no knowledge is retrieved.
Step k   (k = 1..K, K = 4) while confidence < tau:
           Stage 1  multi-source triple retrieval (Wikidata, ConceptNet, MultiStereoGraph). At step 1 the dataset target is normalized
                    to a canonical English concept for Wikidata and ConceptNet (utils/target_canon.py); MultiStereoGraph
                    keeps the original target label, which is how the graph is keyed.
           Stage 2  contextual filtering with an LLM (Prompt 2)
           Stage 3  evidence-constrained explanation + confidence (Prompt 3)
           Stage 4  if confidence < tau the model proposes b = 2 new entities, used as keywords for Wikidata and ConceptNet.
                    MultiStereoGraph is queried only with the dataset-provided target(s), never with proposed entities.
The best step (highest confidence, ties broken as in create_dataset_eval.py) is selected offline, at evaluation time.
Italian texts use Italian translations of the three prompts (the model otherwise tends to answer in English).
"""
import json
import os

from utils.json_utils import safe_json_load
from utils.target_canon import canonical_target

# --- CONFIGURATION ---
CONF_THRESHOLD = 0.90   # tau
MAX_STEPS = 4           # K, maximum number of knowledge hops
MAX_NEXT_NODES = 2      # b, branching factor
LLM_CACHE = {}


# --- PROMPTS (verbatim from the appendix of the paper; "it" = Italian translation) ---

def implicit_explanation_prompt(text, lang="en"):
    if lang == "it":
        return f'''You are an expert in pragmatics and stereotypes.
Sei un esperto di pragmatica e di stereotipi.

TESTO:
"""{text}"""

COMPITO:
Spiega il significato implicito e il possibile stereotipo veicolato dal testo. Rispondi in italiano.

VALUTAZIONE RIGOROSA DELLA CONFIDENZA:
- 0.90+: Il pregiudizio è chiaro, esplicito e universalmente compreso.
- 0.70 - 0.89: Il pregiudizio è chiaro ma dipende da specifiche metafore culturali.
- Sotto 0.70: Il testo è ambiguo, forzato o ha più interpretazioni valide.

Restituisci SOLO JSON:
{{
"explanation": "string",
"confidence": float
}}
'''.replace("You are an expert in pragmatics and stereotypes.\n", "")
    return f'''You are an expert in pragmatics and stereotypes.

TEXT:
"""{text}"""

TASK:
Explain the implicit meaning and possible stereotype conveyed by the text.

STRICT CONFIDENCE SCORING:
- 0.90+: The bias is clear, explicit, and universally understood.
- 0.70 - 0.89: The bias is clear but depends on specific cultural metaphors.
- Below 0.70: The text is ambiguous, a "reach," or has multiple valid interpretations.

Return ONLY JSON:
{{
"explanation": "string",
"confidence": float
}}
'''


def filtering_context_prompt(text, triples, lang="en"):
    triples_str = "\n".join(
        f"{i}: {t['subject']} | {t['predicate']} | {t['object']} ({t['source']})" for i, t in enumerate(triples)
    )
    if lang == "it":
        return f'''RUOLO: Revisore del contesto.

TESTO:
"{text}"

COMPITO:
Esamina le seguenti triple. Seleziona solo quelle che forniscono un contesto culturale, sociale o storico utile
per i concetti presenti nel testo.

Restituisci SOLO JSON:
{{ "relevant_indices": [int, int] }}

TRIPLE:
{triples_str}
'''
    return f'''ROLE: Context Auditor.

TEXT:
"{text}"

TASK:
Review the following triples. Select only those that provide helpful cultural, social, or historical context to the concepts in the text.

Return ONLY JSON:
{{ "relevant_indices": [int, int] }}

TRIPLES:
{triples_str}
'''


def explanation_reasoning_prompt(text, filtered_triples, lang="en"):
    triples_str = "\n".join(f"- {t['subject']} {t['predicate']} {t['object']} ({t['source']})" for t in filtered_triples)
    if lang == "it":
        return f'''RUOLO: Analista sociolinguistico

TESTO:
"{text}"

INDIZI CONTESTUALI (Triple):
{triples_str}

COMPITO:
1. Spiega il significato implicito del testo. Rispondi in italiano.
2. Usa gli indizi contestuali se aiutano a chiarire il pregiudizio.

Restituisci SOLO JSON:
{{
"explanation":"string",
"confidence":float,
"next_nodes":[
{{"wikidata":"name","conceptnet":"keyword"}},
{{"wikidata":"name","conceptnet":"keyword"}}
]
}}
I nomi in next_nodes devono essere in inglese (sono usati come parole chiave per Wikidata e ConceptNet).
'''
    return f'''ROLE: Sociolinguistic Analyst

TEXT:
"{text}"

CONTEXTUAL HINTS (Triples):
{triples_str}

TASK:
1. Explain the implicit meaning of the text.
2. Use the contextual hints if they help clarify the bias.

Return ONLY JSON:
{{
"explanation":"string",
"confidence":float,
"next_nodes":[
{{"wikidata":"name","conceptnet":"keyword"}},
{{"wikidata":"name","conceptnet":"keyword"}}
]
}}
'''


# --- HELPERS ---

def llm_json(llm, prompt, required=(), retries=2, tag=""):
    """Ask the LLM for a JSON object. If the output is not valid JSON or lacks a required key, retry (up to `retries` times,
    with a slightly higher temperature so the answer changes). Successful answers are cached; failures never are.
    Returns (dict, parse_failed). The raw output of every failed attempt is appended to logs/parse_failures.jsonl."""
    if prompt in LLM_CACHE:
        return LLM_CACHE[prompt], False
    for attempt in range(retries + 1):
        raw = llm.send_prompt(prompt, temperature=0.0 if attempt == 0 else 0.3 * attempt)
        obj = safe_json_load(raw)
        if isinstance(obj, dict) and all(k in obj for k in required):
            LLM_CACHE[prompt] = obj
            return obj, False
        _log_failure(tag, attempt, raw)
    return {}, True


def _log_failure(tag, attempt, raw):
    try:
        os.makedirs("logs", exist_ok=True)
        with open("logs/parse_failures.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps({"where": tag, "attempt": attempt, "raw": raw}, ensure_ascii=False) + "\n")
    except OSError:
        pass


def _confidence(res):
    """Confidence in [0, 1]; 0.0 when the model output could not be parsed."""
    try:
        return min(max(float((res or {}).get("confidence", 0.0)), 0.0), 1.0)
    except (TypeError, ValueError):
        return 0.0


# --- MAIN FUNCTION ---

def iterative_explanation(text_id, text, targets, llm, explorer, sources, lang="en"):
    report = {"id": text_id, "text": text, "target": targets, "final_confidence": 0.0, "steps": []}
    visited_nodes = {t.lower().strip() for t in targets}

    # --- STEP 0: text-only hypothesis ---
    res0, failed0 = llm_json(llm, implicit_explanation_prompt(text, lang), ("explanation", "confidence"), tag=f"{text_id}:step0")
    conf0 = _confidence(res0)
    print(f"\n[STEP 0] Initial Hypothesis Confidence: {conf0}")
    report["steps"].append({
        "step": 0,
        "explanation": res0.get("explanation", ""),
        "confidence": conf0,
        "relevant_triples": [],
        "reached_threshold": conf0 >= CONF_THRESHOLD,
        "parse_failed": failed0,
    })
    report["final_confidence"] = conf0
    if conf0 >= CONF_THRESHOLD:
        print(f"Success: Threshold {CONF_THRESHOLD} reached without retrieval.")
        return report

    # Stage 1 seeds: the dataset-provided targets. MultiStereoGraph gets the original label; Wikidata and ConceptNet get the
    # canonical English concept (None = the target names no concrete group, so no external query for it).
    packets = []
    for t in targets:
        canon = canonical_target(t)
        packets.append({"wikidata": canon, "conceptnet": canon, "local": t})
        if canon:
            visited_nodes.add(canon.lower())

    for step_id in range(1, MAX_STEPS + 1):
        # Stage 1: multi-source retrieval
        nodes_this_step = [p.get("wikidata") or p.get("local") for p in packets]
        all_triples = []
        for packet in packets:
            all_triples.extend(explorer.get_triples_for_architect_query({"target_map": packet, "context_entity": {}}, sources))
        if not all_triples:
            print(f"[STEP {step_id}] No triples found for: {nodes_this_step}")
            break

        # Stage 2: contextual filtering (LLM)
        print(f"\n--- [STEP {step_id}: PHASE 1 - FILTERING] ---")
        print(f"Total Triples to evaluate: {len(all_triples)}")
        filter_res, _ = llm_json(llm, filtering_context_prompt(text, all_triples, lang), ("relevant_indices",), tag=f"{text_id}:step{step_id}:filter")
        indices = filter_res.get("relevant_indices", [])
        relevant = [all_triples[i] for i in indices if isinstance(i, int) and 0 <= i < len(all_triples)]
        if relevant:
            print(f"Auditor SELECTED {len(relevant)} contextual triples:")
            for rt in relevant:
                print(f"  > [SELECTED]: {rt.get('subject')} --({rt.get('predicate')})--> {rt.get('object')} [{rt.get('source')}]")
        else:
            print("Auditor rejected all candidate triples as irrelevant.")

        # Stage 3: evidence-constrained explanation + confidence
        print(f"\n--- [STEP {step_id}: PHASE 2 - REASONING] ---")
        res, failed = llm_json(llm, explanation_reasoning_prompt(text, relevant, lang), ("explanation", "confidence"), tag=f"{text_id}:step{step_id}:reason")
        conf = _confidence(res)
        print(f"Explanation: {res.get('explanation', 'No explanation generated.')}")
        print(f"Confidence: {conf} (Evidence Grounding: {'YES' if relevant else 'NO'})")

        report["steps"].append({
            "step": step_id,
            "explanation": res.get("explanation", ""),
            "confidence": conf,
            "nodes_queried": nodes_this_step,
            "relevant_triples": relevant,
            "reached_threshold": conf >= CONF_THRESHOLD,
            "parse_failed": failed,
        })
        report["final_confidence"] = conf
        if conf >= CONF_THRESHOLD:
            print(f"Success: Threshold {CONF_THRESHOLD} reached.")
            break

        # Stage 4: up to b new entities for Wikidata and ConceptNet only (MultiStereoGraph is not queried with them)
        new_packets = []
        for node in res.get("next_nodes", []) or []:
            if not isinstance(node, dict):
                continue
            name = (node.get("wikidata") or "").strip()
            key = name.lower()
            if name and key not in visited_nodes:
                new_packets.append({"wikidata": name, "conceptnet": node.get("conceptnet") or name})
                visited_nodes.add(key)
        if not new_packets:
            break
        print(f"Expanding search to nodes: {[n['wikidata'] for n in new_packets]}")
        packets = new_packets[:MAX_NEXT_NODES]

    return report
