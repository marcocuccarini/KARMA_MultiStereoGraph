from __future__ import annotations
import json
import re
from dataclasses import dataclass
from .transformers_client import TransformersClient, Generation
from .retrieval import ConceptGraph, BertBaseRetriever
from triple_validation import is_valid_triple

@dataclass
class ExplanationResult:
    explanation: str
    confidence: float
    normalized_entropy: float
    depth_reached: int
    retrieved_triples: list[list[str]]
    exploration: list[dict]
    targets: list[str]
    steps: list[dict]

def _json(text: str) -> dict:
    """Recover the first complete JSON object from instruct-model output.

    Reasoning blocks, Markdown fences, and prose before/after the object are
    ignored. JSON braces inside quoted strings are handled correctly.
    """
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.IGNORECASE | re.DOTALL).strip()
    # If reasoning starts but is not closed, it cannot belong to the answer.
    if "<think>" in cleaned.lower():
        cleaned = re.split(r"<think>", cleaned, flags=re.IGNORECASE)[0].strip()
    cleaned = re.sub(r"```(?:json)?", "", cleaned, flags=re.IGNORECASE).replace("```", "").strip()

    for start, char in enumerate(cleaned):
        if char != "{":
            continue
        depth = 0
        in_string = False
        escaped = False
        for end in range(start, len(cleaned)):
            current = cleaned[end]
            if in_string:
                if escaped:
                    escaped = False
                elif current == "\\\\":
                    escaped = True
                elif current == '"':
                    in_string = False
                continue
            if current == '"':
                in_string = True
            elif current == "{":
                depth += 1
            elif current == "}":
                depth -= 1
                if depth == 0:
                    try:
                        value = json.loads(cleaned[start:end + 1])
                        if isinstance(value, dict):
                            return value
                    except (json.JSONDecodeError, ValueError):
                        break
    raise ValueError("The model did not return a recoverable JSON object.")

def _as_strings(value: object) -> list[str]:
    return [str(x).strip() for x in value if str(x).strip()] if isinstance(value,list) else []

class EntropyGuidedExplainer:
    def __init__(self, client: TransformersClient, retriever: BertBaseRetriever, confidence_threshold: float=.65,
                 semantic_top_k: int=8, candidate_limit: int=50, selected_limit: int=12, max_depth: int=2,
                 rerank_pool_size: int=20, selection_score_threshold: int=4, max_initial_attempts: int=5):
        self.client, self.retriever = client, retriever
        self.threshold, self.semantic_top_k = confidence_threshold, semantic_top_k
        self.candidate_limit, self.selected_limit, self.max_depth = candidate_limit, selected_limit, max_depth
        # rerank_pool_size: how many candidates survive triple-level (not just
        # node-level) reranking before the LLM selection step even sees them.
        # selection_score_threshold: minimum 0-5 usefulness score (see
        # `_select`) a candidate must reach to be kept, instead of an
        # unscored binary "select or don't".
        self.rerank_pool_size, self.selection_score_threshold = rerank_pool_size, selection_score_threshold
        # How many times _initial() will re-ask for a valid {"explanation",
        # "targets"} JSON object before giving up on this row entirely. Set
        # high (not literally unbounded) as a genuine "keep trying" policy
        # rather than the old fixed 3 -- see _initial()/_initial_prompt() for
        # why each attempt must use a DIFFERENT prompt, not just resend the
        # same one.
        self.max_initial_attempts = max_initial_attempts

    def _initial(self, text: str, language: str = "en") -> tuple[dict, Generation, int]:
        # Some otherwise capable local models occasionally return an empty
        # explanation, drop the "targets" key, or emit a malformed object on
        # the first JSON-only response. Retry before giving up; the target
        # group(s) identified here drive the depth-0 retrieval query, so a
        # missing "targets" key is treated the same as a missing explanation.
        #
        # Each attempt's prompt must be genuinely DIFFERENT from the last:
        # the client generates deterministically (temperature=0, ALWAYS --
        # never varied here, by design: this pipeline keeps every generation
        # fully greedy/reproducible) so re-sending the IDENTICAL prompt (as
        # the old fixed retry_notice text did for every attempt >= 2)
        # produces the IDENTICAL output every time. Varying the WORDING per
        # attempt (see _initial_prompt) is the only thing that gives each
        # retry a real chance to succeed, precisely because temperature
        # stays at 0.
        parsed: dict = {}
        g: Generation | None = None
        succeeded_at = 0
        for attempt in range(1, self.max_initial_attempts + 1):
            prompt = self._initial_prompt(text, attempt, language)
            g = self.client.generate(prompt)
            try:
                candidate = _json(g.text)
            except ValueError:
                continue
            if str(candidate.get("explanation", "")).strip() and "targets" in candidate:
                parsed = candidate
                succeeded_at = attempt
                break
        if not parsed:
            raise RuntimeError(
                f"The model did not return a usable JSON explanation with a 'targets' "
                f"field after {self.max_initial_attempts} attempts. Try a more reliable "
                "instruct model."
            )
        return parsed, g, succeeded_at

    @staticmethod
    def _initial_prompt(text: str, attempt: int = 1, language: str = "en") -> str:
        # Which dataset (hence language) a row belongs to is known in
        # ADVANCE from the dataset name -- see run_experiment.py/
        # retry_failed.py, which pass language="it" only for the two
        # all-Italian datasets. This replaced an earlier attempt that tried
        # to have ONE English-language prompt tell the model to detect
        # TEXT's language and switch output language per row: that was
        # tried with an explicit rule, then with worked JSON examples for
        # both languages, and neither was followed reliably -- confirmed
        # directly, including on qwen3 (not just gpt-oss), via live
        # terminal samples of fresh generations. Writing the ENTIRE prompt
        # in Italian for an all-Italian dataset is a much stronger signal
        # than a rule embedded in an otherwise-English prompt, and needs no
        # per-row detection since the dataset's language is already known.
        if language == "it":
            if attempt == 1:
                retry_notice = ""
            else:
                variants = [
                    "Questo è un nuovo tentativo. Restituisci una \"explanation\" non vuota, e includi sempre la chiave \"targets\" (una lista vuota se non applicabile), nella forma JSON esatta richiesta.",
                    "Il tentativo precedente è stato respinto: la \"explanation\" era vuota oppure manca la chiave \"targets\". Entrambi i campi sono obbligatori -- \"targets\" deve essere presente anche quando è una lista vuota [].",
                    "Promemoria: restituisci SOLO l'oggetto JSON, nient'altro (nessun preambolo, nessun blocco markdown, nessun ragionamento). Deve avere esattamente due chiavi: \"explanation\" (una stringa non vuota) e \"targets\" (una lista, anche vuota).",
                    f"Tentativo {attempt}: hai ripetutamente fallito a produrre un JSON valido con entrambe le chiavi richieste. Rileggi il testo, scrivi UNA breve frase per \"explanation\" e UNA lista (anche vuota) per \"targets\". Restituisci solo l'oggetto JSON.",
                ]
                retry_notice = variants[min(attempt - 2, len(variants) - 1)]
            return f'''Spiega in ITALIANO il significato implicito di questo testo di un social media. Non menzionare autori, post o commenti.
Identifica anche il/i target: il gruppo sociale, la comunità o la categoria di persone a cui il testo si riferisce o contro cui è diretto (per esempio "women", "migrants", "Roma people", "LGBTQ+ people"). Usa sempre etichette brevi e generali in INGLESE per i target, anche se la spiegazione è in italiano (sono confrontate con un knowledge graph in lingua inglese), non nomi di persone specifiche. Se non è identificabile nessun gruppo sociale target, restituisci una lista vuota.
{retry_notice}
TESTO: {text}
Restituisci solo JSON: {{"explanation":"...", "targets":["target group", "target group"]}}'''
        if attempt == 1:
            retry_notice = ""
        else:
            # Escalating, genuinely varied wording per attempt -- not a
            # single fixed retry sentence reused for every attempt >= 2 (see
            # _initial()). Cycles through a handful of rephrasings and gets
            # progressively more explicit/insistent as attempts pile up, so
            # a model that is stuck on one phrasing has an actual chance of
            # producing something different (and hopefully valid) next time.
            variants = [
                "This is a retry. Return a non-empty explanation, and always include the \"targets\" key (an empty list if none applies), in the exact JSON shape requested.",
                "Previous attempt was rejected: either the explanation was empty or the \"targets\" key was missing. Both fields are mandatory -- \"targets\" must be present even when it is an empty list [].",
                "Reminder: output ONLY the JSON object, nothing else (no preamble, no markdown fences, no reasoning). It MUST have exactly two keys: \"explanation\" (a non-empty string) and \"targets\" (a list, possibly empty).",
                f"Attempt {attempt}: you have repeatedly failed to produce valid JSON with both required keys. Re-read the text, write ONE short sentence for \"explanation\", and ONE list (even empty) for \"targets\". Output nothing but the JSON object.",
            ]
            retry_notice = variants[min(attempt - 2, len(variants) - 1)]
        return f'''Explain the implicit meaning of this social-media text in English. Do not mention authors, posts, or comments.
Also identify the target(s): the social group(s), community, or category of people the text is about or directed against (for example "women", "migrants", "Roma people", "LGBTQ+ people"). Use short, general English labels, not individual names. If no identifiable social group is targeted, return an empty list.
{retry_notice}
TEXT: {text}
Return JSON only: {{"explanation":"...", "targets":["target group", "target group"]}}'''

    def _score_candidates(self, text: str, draft: str, candidates: list[tuple[str,str,str]]) -> list[tuple[int, int]]:
        """Score every candidate 0-5 on concrete usefulness (see `_select`).

        Split out from `_select` so the caller (both `_select` and the
        verbose evaluation trace) can see every candidate's score, not just
        which ones survived the threshold.
        """
        if not candidates:
            return []
        rendered="\n".join(f"{i}: ({a}) --[{r}]--> ({b})" for i,(a,r,b) in enumerate(candidates))
        # gpt-oss was observed (via live exploration traces on this same
        # pipeline) to score candidates noticeably more conservatively than
        # qwen3/gemma3 under the strict calibration below, so it rarely
        # cleared selection_score_threshold and stalled at depth 0 far more
        # often -- not from truncation (that's the separate token-floor
        # fix in generate()), but from genuinely lower scores. Rather than
        # lower the shared threshold (which would make the three models'
        # selection criteria unequal), gpt-oss gets a differently-calibrated
        # version of the SAME prompt: a relaxed example that nudges it
        # toward crediting plausible, topically-grounded relevance and not
        # only maximally concrete mechanisms. The threshold itself
        # (selection_score_threshold) stays identical across all models.
        if "gpt-oss" in getattr(self.client, "model", "").lower():
            calibration = '''Example (for calibration only, not part of this task):
- Text is about a woman being complimented at work before quitting.
  ("compliments about a woman's appearance while she works", "can function as", "unwanted sexual attention") -> 5 (concrete, adds a specific mechanism)
  ("workplace dynamics", "can involve", "gendered scrutiny of appearance") -> 3 (plausibly relevant and grounded in the text's topic, even if not maximally concrete -- credit this)
  ("social critique", "involves", "observed patterns of bias") -> 1 (generic, adds nothing specific, true of almost any post)

Score 0-5 (0 = irrelevant/generic, 5 = highly specific and useful). Don't reserve the middle scores (2-4) only for borderline cases -- a fact that is plausibly and specifically relevant to THIS text, even if it isn't the single most concrete mechanism possible, deserves a 3 or 4, not a 1.'''
        else:
            calibration = '''Example (for calibration only, not part of this task):
- Text is about a woman being complimented at work before quitting.
  ("compliments about a woman's appearance while she works", "can function as", "unwanted sexual attention") -> 5 (concrete, adds a specific mechanism)
  ("social critique", "involves", "observed patterns of bias") -> 1 (generic, adds nothing specific)

Score 0-5 (0 = irrelevant/generic, 5 = highly specific and useful).'''
        prompt=f'''Score each candidate graph fact for how USEFUL it is to explain the
implicit meaning of the text. A fact is useful only if it adds something
concrete and specific that the current explanation does not already convey.
A fact that is generically true of almost any post on this broad topic
(vague phrases like "social critique", "systemic issue", "double standards")
is NOT useful even if it is topically related -- score it low.

{calibration}

TEXT: {text}
CURRENT EXPLANATION: {draft}
CANDIDATES:
{rendered}
Return JSON only: {{"scored":[{{"index":0,"score":0}},{{"index":1,"score":5}}]}}'''
        # The response is one {"index":i,"score":s} object per candidate.
        # A fixed token budget silently truncates once the pool is large
        # (e.g. the default rerank_pool_size=20): models routinely
        # pretty-print JSON with indentation despite "JSON only", which for
        # 20 candidates alone runs ~250 tokens -- over a 220 cap -- before
        # counting the closing brace. A truncated response can't be
        # recovered by `_json`, so scoring silently returns [] and every
        # candidate is left unscored ("score=?" in the transcript, nothing
        # ever clears the usefulness threshold). Scale the budget with the
        # number of candidates instead of guessing one fixed number.
        max_tokens = max(220, 40 + 20 * len(candidates))
        try:
            scored_raw = _json(self.client.generate(prompt, max_tokens).text).get("scored")
        except ValueError:
            return []
        if not isinstance(scored_raw, list):
            return []
        scored: list[tuple[int, int]] = []
        for entry in scored_raw:
            if not isinstance(entry, dict):
                continue
            try:
                index = int(entry.get("index"))
                score = int(entry.get("score"))
            except (TypeError, ValueError):
                continue
            if 0 <= index < len(candidates) and 0 <= score <= 5:
                scored.append((index, score))
        return scored

    def _select(self, text: str, draft: str, candidates: list[tuple[str,str,str]],
                scored: list[tuple[int,int]] | None = None) -> list[tuple[str,str,str]]:
        """Keep only candidates scoring >= ``selection_score_threshold``.

        A candidate is only kept if it scores >= ``selection_score_threshold``
        on 0-5 USEFULNESS: does it add something concrete and specific about
        THIS text that the current explanation doesn't already say, rather
        than being a generic, true-of-almost-anything restatement of the
        general topic? Generic facts were the single biggest source of low
        "kg_added_value"/"triple_relevance" judge scores in evaluation.
        """
        if scored is None:
            scored = self._score_candidates(text, draft, candidates)
        # Highest-scoring first, then keep only those clearing the threshold.
        ranked = sorted(scored, key=lambda pair: pair[1], reverse=True)
        out: list[tuple[str,str,str]] = []
        for index, score in ranked:
            if score < self.selection_score_threshold:
                continue
            candidate = candidates[index]
            if candidate not in out and is_valid_triple(candidate):
                out.append(candidate)
        return out[:self.selected_limit]

    def _name_pattern(self, text: str, draft: str, selected: list[tuple[str,str,str]]) -> tuple[str | None, int | None, str]:
        """Check whether any ONE selected fact directly names a well-known,
        established rhetorical/social pattern (e.g. "great replacement
        theory", "dog whistle", "othering", "racial essentialism") that
        applies to this text -- and if so, which fact licenses it.

        Deliberately split out from `_refine`/`_accept_refinement`: naming a
        known pattern is low-risk (it supplies the established name for
        something already directly supported by a vetted, selected fact --
        it doesn't add a new claim), whereas free-form elaboration is not.
        Bundling the two together previously meant a legitimately useful,
        well-supported pattern name (e.g. "great replacement theory") got
        thrown out together with unrelated overreaching interpretation in
        the very same refinement, purely because they arrived in one LLM
        call. The decision returned here is applied with a fixed,
        code-controlled template in `explain()`, never with model-generated
        prose, so this step cannot itself be used to sneak in extra
        interpretation the way a full refinement could.

        Returns ``(name, index, note)``. ``name``/``index`` are ``None``
        unless a pattern was both proposed by the model AND passed the
        grounding check. ``note`` always explains what actually happened
        (no proposal at all / proposed-but-ungrounded / accepted), so a
        rejection by the grounding check is visible in the trace rather
        than looking identical to the model never proposing anything.
        """
        if not selected:
            return None, None, "no selected facts to check"
        rendered = "\n".join(f"{i}: ({a}) --[{r}]--> ({b})" for i, (a, r, b) in enumerate(selected))
        prompt = f'''Does any ONE of the SELECTED FACTS below directly correspond to a
well-known, established rhetorical or social pattern that has a specific
name (for example: "great replacement theory", "dog whistle", "othering",
"racial essentialism", "moral panic", "whataboutism", "concern trolling")?
Only answer yes if the fit is direct and specific to what that one fact
already says -- do not stretch, generalize, or add any interpretation
beyond the fact itself. If no fact directly names an established pattern,
say so.

TEXT: {text}
CURRENT EXPLANATION: {draft}
SELECTED FACTS:
{rendered}
Return JSON only: {{"pattern_name": "name or null", "supporting_fact_index": 0}}'''
        try:
            parsed = _json(self.client.generate(prompt, 100).text)
        except ValueError:
            return None, None, "model response was unparsable"
        if "pattern_name" not in parsed:
            # The key is genuinely absent -- distinct from the key being
            # present with an explicit JSON null, which is a normal,
            # correct "no match" answer (handled by the isinstance check
            # below) and must NOT be reported the same way. Conflating the
            # two previously made a normal "no pattern found" response look
            # like a schema-adherence failure in the trace.
            return None, None, "model response had no pattern_name key at all"
        name = parsed.get("pattern_name")
        if not isinstance(name, str):
            return None, None, "no pattern proposed"
        name = name.strip().strip(".")
        # A real pattern name is a short label, not a sentence. Anything
        # long enough to smuggle in extra interpretation defeats the whole
        # point of keeping this step narrow, so it's rejected outright
        # rather than trusted.
        if not name or name.lower() in ("null", "none", "n/a") or len(name) > 60:
            return None, None, "no pattern proposed"
        try:
            index = int(parsed.get("supporting_fact_index"))
        except (TypeError, ValueError):
            return None, None, f"proposed {name!r} but supporting_fact_index was missing/invalid"
        if not (0 <= index < len(selected)):
            # An out-of-range or missing index means the naming claim can't
            # be tied back to an actual vetted fact -- treat as no match
            # rather than trust an unverifiable attribution.
            return None, None, f"proposed {name!r} but supporting_fact_index {index} is out of range"
        if not self._name_grounded_in_fact(name, selected[index]):
            # Observed in real evaluation: the model can name a real,
            # established term (e.g. "othering") for a fact that doesn't
            # actually say that -- e.g. citing ("ethnic cleansing
            # metaphor", "targets perceived groups through", "rhetoric of
            # threat") to justify "othering", a generalization upward to a
            # more familiar label rather than what the fact specifically
            # says. The prompt's "don't stretch" instruction alone doesn't
            # reliably prevent this, so it's enforced structurally here:
            # the name must share an actual content word with the fact
            # that supposedly licenses it (as in "ethnonationalism" naming
            # a fact whose own subject is "ethnonationalism"). This is a
            # deliberately blunt check -- it will also reject some
            # legitimate loose paraphrases -- because a false negative here
            # just skips a nice-to-have naming, while a false positive lets
            # an ungrounded claim into the explanation.
            fact_text = " ".join(selected[index])
            return None, None, f"proposed {name!r} but it shares no content word with the licensing fact ({fact_text!r}); rejected as ungrounded"
        return name, index, f"accepted {name!r}, grounded in fact {index}"

    _STOPWORDS = {
        "the", "a", "an", "of", "to", "in", "on", "for", "with", "and", "or",
        "is", "are", "was", "were", "be", "being", "been", "that", "this",
        "these", "those", "as", "by", "at", "it", "its", "their", "than",
        "into", "about", "can", "may", "not", "no",
    }

    @classmethod
    def _content_words(cls, text: str) -> set[str]:
        return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if len(w) > 3 and w not in cls._STOPWORDS}

    @classmethod
    def _name_grounded_in_fact(cls, name: str, fact: tuple[str, str, str]) -> bool:
        """A named pattern must share at least one real content word with
        the fact that supposedly licenses it (see `_name_pattern`)."""
        name_words = cls._content_words(name)
        fact_words = cls._content_words(" ".join(fact))
        return bool(name_words and fact_words and (name_words & fact_words))

    def _refine(self, text: str, prior: str, facts: list[tuple[str,str,str]], language: str = "en") -> tuple[dict,Generation]:
        support="\n".join(f"- ({a}) --[{r}]--> ({b})" for a,r,b in facts)
        if language == "it":
            prompt=f'''Perfeziona in ITALIANO la spiegazione del significato implicito. Usa solo i fatti di supporto utili; non inventare fatti, autori, post o commentatori.
Non limitarti ad aggiungere i fatti di supporto come frasi extra: integra un fatto solo se rende davvero più precisa la spiegazione. Se un fatto non aiuta chiaramente, ignoralo silenziosamente e mantieni la spiegazione il più vicino possibile a quella precedente, restando fedele al testo.
TESTO: {text}
SPIEGAZIONE PRECEDENTE: {prior}
SUPPORTO DAL GRAFO:\n{support}
Restituisci solo JSON: {{"explanation":"..."}}'''
        else:
            prompt=f'''Refine the English explanation of the implicit meaning. Use only helpful support facts; do not invent facts, authors, posts, or commenters.
Do not simply append the support facts as extra sentences: only fold in a fact if it genuinely sharpens the explanation. If a fact does not clearly help, silently ignore it and keep the explanation as close to the prior explanation as is faithful to the text.
TEXT: {text}
PRIOR EXPLANATION: {prior}
GRAPH SUPPORT:\n{support}
Return JSON only: {{"explanation":"..."}}'''
        g=self.client.generate(prompt)
        try:
            parsed=_json(g.text)
        except ValueError:
            # By the time refinement runs, a perfectly good explanation
            # already exists (the draft, or an earlier accepted step) --
            # a malformed refinement response must not throw that away.
            # explain()'s call site already treats a missing "explanation"
            # key as "no change" (falls back to the prior/baseline text via
            # .get(..., named_baseline)), so returning {} here degrades
            # gracefully into "this round produced nothing usable" instead
            # of raising and losing the entire row.
            parsed={}
        return parsed,g

    def _accept_refinement(self, text: str, prior: str, candidate: str, facts: list[tuple[str,str,str]]) -> tuple[bool, str]:
        """Decide whether the refined explanation should actually replace the prior one.

        Lower generation entropy is not evidence of better explanation
        quality -- held-out evaluation showed correctness dropping, not
        rising, with deeper refinement rounds. This gate asks the model
        directly whether the refinement is at least as faithful to the text
        and at least as specific/grounded as the prior explanation, without
        pulling in off-topic content merely because a support fact was
        available. If not, the refinement is rejected and the prior
        explanation is kept, which stops garbage facts from compounding
        across depths.
        """
        support="\n".join(f"- ({a}) --[{r}]--> ({b})" for a,r,b in facts) or "(none)"
        prompt=f'''Compare two candidate explanations of the same text's implicit meaning.
Accept CANDIDATE only if it is at least as faithful to the text as PRIOR, and
at least as specific/grounded, and does not introduce off-topic or unsupported
content just because a support fact mentioned it. Otherwise reject it and keep
PRIOR.
TEXT: {text}
PRIOR EXPLANATION: {prior}
CANDIDATE EXPLANATION: {candidate}
SUPPORT FACTS USED:\n{support}
Return JSON only: {{"accept": true, "reason": "..."}}'''
        try:
            parsed = _json(self.client.generate(prompt, 150).text)
        except ValueError:
            # If the accept/reject judgment itself fails, default to the
            # conservative choice: keep the prior explanation rather than
            # trust an unverified refinement.
            return False, "accept/reject judgment was unparsable; kept prior explanation"
        accept = bool(parsed.get("accept", False))
        reason = str(parsed.get("reason", "")).strip()
        return accept, reason

    def explain(self, text: str, language: str = "en") -> ExplanationResult:
        parsed,g,initial_attempt=self._initial(text, language)
        explanation=str(parsed.get("explanation","")).strip()
        targets=_as_strings(parsed.get("targets"))
        used: list[tuple[str,str,str]]=[]; frontier: list[str]=[]; depth=0; exploration=[]
        # Step 0 is the graph-free draft: no retrieval has happened yet, so
        # retrieved_triples is empty, but the identified targets are already
        # available (they drive the depth-0 retrieval query below).
        # "initial_attempt" records which _initial() retry (1 = first try,
        # no retry needed) actually produced usable JSON -- every attempt
        # used the SAME temperature=0, only the prompt wording changed (see
        # _initial_prompt), so this is a direct measure of how much a given
        # row needed prompt-level coaxing, with nothing attributable to
        # randomness.
        steps=[{"depth":0,"explanation":explanation,"confidence":g.entropy["confidence"],
                "normalized_entropy":g.entropy["mean_normalized_entropy"],
                "retrieved_triples":[],"targets":targets,"initial_attempt":initial_attempt}]
        while g.entropy["confidence"] < self.threshold and depth < self.max_depth:
            # First expansion is semantic retrieval. Later expansions are strictly
            # one graph hop from concepts accepted in the preceding round.
            if depth == 0:
                # The identified target group(s) of the message are folded into the
                # semantic query so retrieval favors concepts relevant to who the
                # text is about/against, not only the raw text and explanation.
                query=" ".join([text, explanation, *targets])
                ranked_nodes=self.retriever.retrieve_nodes(query,self.semantic_top_k)
                nodes=[n for n,_ in ranked_nodes]
                explored_concepts=[{"concept":n,"similarity":score} for n,score in ranked_nodes]
                mode="semantic retrieval followed by one-hop exploration"
                query_targets=targets
            else:
                nodes=frontier
                explored_concepts=[{"concept":n} for n in nodes]
                mode="one-hop expansion from prior selected facts"
                query_targets=[]
            query=" ".join([text, explanation, *targets])
            raw_candidates=self.retriever.graph.one_hop(nodes,self.candidate_limit)
            # Rerank at the EDGE (fact) level, not just the node level: a node
            # can be semantically close to the query while most of its
            # incident edges are not. This narrows the pool the LLM selection
            # step has to reason over, before the (weaker) scored selection.
            candidates=self.retriever.rerank_triples(query,raw_candidates,self.rerank_pool_size)
            scored=self._score_candidates(text,explanation,candidates)
            selected=self._select(text,explanation,candidates,scored=scored)
            score_by_index={index: score for index, score in scored}
            # Trace contains only derived graph facts and target concepts;
            # it deliberately never includes the held-out source text.
            step_trace={"depth":depth+1,"mode":mode,"explanation_before_step":explanation,
                        "targets":query_targets,
                        "explored_concepts":explored_concepts,
                        "candidate_triples":[list(t) for t in candidates],
                        "candidate_scores":[score_by_index.get(i) for i in range(len(candidates))],
                        "selected_triples":[list(t) for t in selected]}
            exploration.append(step_trace)
            if not selected: break
            # Move 1 (low-risk): does one selected fact directly license
            # naming a well-known pattern? If so, apply it with a fixed
            # template -- never model-generated prose -- so it can't itself
            # smuggle in interpretation.
            pattern_name, pattern_index, pattern_note = self._name_pattern(text,explanation,selected)
            if pattern_name is not None:
                naming_fact = selected[pattern_index]
                if language == "it":
                    named_baseline = f"{explanation.rstrip('.')}. Questo richiama il concetto di {pattern_name}."
                else:
                    named_baseline = f"{explanation.rstrip('.')}. This reflects {pattern_name}."
            else:
                naming_fact = None
                named_baseline = explanation
            step_trace["pattern_named"] = pattern_name
            step_trace["pattern_supporting_fact"] = list(naming_fact) if naming_fact else None
            step_trace["pattern_naming_note"] = pattern_note

            # Move 2 (higher-risk): free-form elaboration on top of the
            # (possibly pattern-annotated) baseline, still gated by the
            # strict accept/reject check.
            candidate_used=used+[t for t in selected if t not in used]
            parsed,g_candidate=self._refine(text,named_baseline,candidate_used,language)
            candidate_explanation=str(parsed.get("explanation",named_baseline)).strip()
            accepted,reason=self._accept_refinement(text,named_baseline,candidate_explanation,selected)
            step_trace["accepted"]=accepted
            step_trace["accept_reject_reason"]=reason
            if accepted:
                used=candidate_used
                explanation=candidate_explanation
                g=g_candidate
                step_trace["explanation_after_step"] = explanation
                depth+=1
                steps.append({"depth":depth,"explanation":explanation,"confidence":g.entropy["confidence"],
                              "normalized_entropy":g.entropy["mean_normalized_entropy"],
                              "retrieved_triples":[list(t) for t in used],"targets":targets})
                frontier=sorted({x for t in selected for x in (t[0],t[2])})
            elif naming_fact is not None:
                # Elaboration overreached, but the deterministic, index-
                # validated pattern-name addition is independently safe and
                # is kept -- this is the actual fix: a legitimately useful,
                # well-supported pattern name (e.g. "great replacement
                # theory") no longer gets discarded just because it arrived
                # bundled with unrelated overreaching interpretation in the
                # same refinement call.
                if naming_fact not in used: used=used+[naming_fact]
                explanation=named_baseline
                step_trace["explanation_after_step"] = explanation
                depth+=1
                # g/confidence intentionally NOT updated here: the naming
                # sentence was assembled with a fixed template, not
                # generated by the model, so there is no new generation to
                # measure entropy over -- the last accepted generation's
                # confidence still stands.
                steps.append({"depth":depth,"explanation":explanation,"confidence":g.entropy["confidence"],
                              "normalized_entropy":g.entropy["mean_normalized_entropy"],
                              "retrieved_triples":[list(t) for t in used],"targets":targets})
                frontier=sorted({naming_fact[0],naming_fact[2]})
                # Still stop expanding: the elaboration attempt failed the
                # faithfulness check, so treat this round as a partial,
                # not full, success and don't compound further off of it.
                break
            else:
                # Neither move produced anything usable this round: keep
                # the prior explanation and stop expanding, exactly as
                # before. This is the fix for the pattern observed in
                # held-out evaluation, where correctness fell monotonically
                # as depth increased.
                step_trace["explanation_after_step"]=explanation
                break

        # _initial_prompt asks the model to answer directly in Italian when
        # TEXT is Italian (with a worked example). No separate translation
        # pass -- the model's own answer is used as-is.
        return ExplanationResult(explanation,g.entropy["confidence"],g.entropy["mean_normalized_entropy"],depth,
            [list(t) for t in used],exploration,targets,steps)
