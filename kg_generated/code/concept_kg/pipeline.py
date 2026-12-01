"""Open, LLM-built concept knowledge graph.

The persistent graph is deliberately just a JSON list of triples:
    [["subject", "relation", "object"], ...]
Explanations and model reasoning are used only while building the graph.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Protocol


Triple = tuple[str, str, str]
EventHandler = Callable[[str, object], None]


class ChatModel(Protocol):
    def send_prompt(self, prompt: str) -> str | None: ...


@dataclass
class BuildResult:
    explanation: str
    initial_triples: list[Triple]
    expanded_triples: list[Triple]
    normalized_triples: list[Triple]


def _clean_text(value: object) -> str:
    """Normalise whitespace only; never silently change a concept's meaning."""
    return re.sub(r"\s+", " ", str(value or "")).strip(" \t\n\r.,;")


def canonical_key(triple: Triple) -> tuple[str, str, str]:
    return tuple(part.casefold() for part in triple)  # type: ignore[return-value]


# The graph is intended to describe reusable concepts, not the message that
# happened to express them.  These labels identify a source, participant, or
# conversational turn rather than a general-world concept.
_SOURCE_LABEL_PATTERN = re.compile(
    r"\b(?:user|author|poster|speaker|writer|commenter|op|original post|"
    r"post content|poster's|commenter's|commenter response|comment|response|"
    r"message|text|tweet)\b",
    flags=re.IGNORECASE,
)


def is_general_concept_triple(triple: Triple) -> bool:
    """Return whether a triple is source-neutral enough for the concept graph."""
    subject, relation, obj = triple
    # Participant/source labels in a node make a fact specific to one message.
    if _SOURCE_LABEL_PATTERN.search(subject) or _SOURCE_LABEL_PATTERN.search(obj):
        return False
    # Relations about writing, saying, or responding describe discourse, not
    # the reusable concept behind it.
    if re.search(r"\b(?:states|says|writes|comments|replies|responds|describes)\b", relation, re.I):
        return False
    return True


def filter_general_concept_triples(triples: Iterable[Triple]) -> list[Triple]:
    return [triple for triple in deduplicate(triples) if is_general_concept_triple(triple)]


def deduplicate(triples: Iterable[Triple]) -> list[Triple]:
    result: list[Triple] = []
    seen: set[tuple[str, str, str]] = set()
    for raw in triples:
        if not isinstance(raw, (list, tuple)) or len(raw) != 3:
            continue
        triple = tuple(_clean_text(part) for part in raw)  # type: ignore[assignment]
        if not all(triple):
            continue
        key = canonical_key(triple)
        if key not in seen:
            seen.add(key)
            result.append(triple)
    return result


def _json_from_response(raw: str | None) -> object | None:
    if not raw:
        return None
    raw = re.sub(r"^\s*```(?:json)?\s*|\s*```\s*$", "", raw.strip(), flags=re.I)
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        # Models sometimes add one sentence around valid JSON. Extract the
        # outer JSON container rather than accepting arbitrary prose.
        starts = [i for i in (raw.find("{"), raw.find("[")) if i >= 0]
        if not starts:
            return None
        start = min(starts)
        end = max(raw.rfind("}"), raw.rfind("]"))
        if end <= start:
            return None
        try:
            return json.loads(raw[start : end + 1])
        except json.JSONDecodeError:
            return None


def parse_triples(raw: str | None) -> list[Triple]:
    data = _json_from_response(raw)
    if isinstance(data, dict):
        data = data.get("triples", [])
    return filter_general_concept_triples(data if isinstance(data, list) else [])


def parse_explanation(raw: str | None) -> str:
    """Read the required explanation field without accepting arbitrary prose."""
    data = _json_from_response(raw)
    if isinstance(data, dict):
        value = data.get("explanation", "")
        if isinstance(value, str):
            return _clean_text(value)
        # A few models return a structured explanation despite the requested
        # string. Preserve its content as valid JSON-derived explanation text.
        if isinstance(value, (dict, list)):
            return _clean_text(json.dumps(value, ensure_ascii=False))
    return ""


def _triples_json(triples: Iterable[Triple]) -> str:
    return json.dumps([list(t) for t in triples], ensure_ascii=False, indent=2)


class TripleStore:
    """A JSON file whose complete persisted representation is only triples."""

    def __init__(self, path: str | Path):
        self.path = Path(path)

    def load(self) -> list[Triple]:
        if not self.path.exists():
            return []
        try:
            return parse_triples(self.path.read_text(encoding="utf-8"))
        except OSError as exc:
            raise RuntimeError(f"Cannot read graph file {self.path}: {exc}") from exc

    def save(self, triples: Iterable[Triple]) -> list[Triple]:
        clean = filter_general_concept_triples(triples)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix(self.path.suffix + ".tmp")
        temporary.write_text(_triples_json(clean) + "\n", encoding="utf-8")
        temporary.replace(self.path)
        return clean


class ConceptKGBuilder:
    def __init__(
        self,
        llm: ChatModel,
        expansion_rounds: int = 2,
        max_triples_per_round: int = 12,
        on_event: EventHandler | None = None,
    ):
        self.llm = llm
        self.expansion_rounds = max(0, expansion_rounds)
        self.max_triples_per_round = max(1, max_triples_per_round)
        self.on_event = on_event or (lambda _name, _value: None)

    def _ask(self, prompt: str) -> str | None:
        return self.llm.send_prompt(prompt)

    def build(self, text: str, existing_triples: Iterable[Triple] = ()) -> BuildResult:
        text = _clean_text(text)
        if not text:
            raise ValueError("Text cannot be empty.")

        # Some otherwise capable local models occasionally emit an empty or
        # wrongly shaped object on their first JSON-only response. Retry the
        # explanation stage before giving up; extraction never begins without it.
        explanation = ""
        for attempt in range(1, 4):
            raw_explanation = self._ask(self._explanation_prompt(text, attempt))
            explanation = parse_explanation(raw_explanation)
            if explanation:
                break
            self.on_event("explanation_retry", attempt)
        if not explanation:
            raise RuntimeError(
                "The model did not return a usable JSON explanation after 3 attempts. "
                "Try a more reliable instruct model or run the command again."
            )
        self.on_event("explanation", explanation)

        initial = parse_triples(self._ask(self._extract_prompt(text, explanation)))
        self.on_event("initial_triples", initial)

        working = initial[:]
        for number in range(1, self.expansion_rounds + 1):
            additions = parse_triples(self._ask(self._expand_prompt(text, explanation, working)))
            known = {canonical_key(t) for t in working}
            additions = [t for t in additions if canonical_key(t) not in known]
            additions = additions[: self.max_triples_per_round]
            self.on_event(f"expansion_{number}", additions)
            if not additions:
                break
            working = filter_general_concept_triples([*working, *additions])

        normalized = parse_triples(
            self._ask(self._normalization_prompt(text, explanation, working, list(existing_triples)))
        )
        # A malformed/empty normalisation response must never erase useful work.
        if not normalized:
            normalized = working
        self.on_event("normalized_triples", normalized)
        return BuildResult(explanation, initial, working, normalized)

    @staticmethod
    def _explanation_prompt(text: str, attempt: int = 1) -> str:
        retry_notice = "" if attempt == 1 else "This is a retry. Return a non-empty explanation string in the exact JSON shape requested."
        return f'''You explain implicit meaning in social-media messages.

{retry_notice}

The input text may be Italian, English, or another language. Write the
explanation ONLY in clear English. Do not translate the input verbatim unless
needed for clarity.

TEXT:
"""{text}"""

Write a concise explanation of the literal meaning, the likely implicit meaning,
and the concepts needed to explain it. Do not claim an intention as certain when
it is only an inference. This explanation will be used to build a concept graph.

Return ONLY JSON in this exact shape:
{{"explanation":"..."}}'''

    @staticmethod
    def _extract_prompt(text: str, explanation: str) -> str:
        return f'''Build an open concept graph from a text and its explanation.

TEXT:
"""{text}"""

EXPLANATION:
"""{explanation}"""

Return 3 to 12 useful, SOURCE-NEUTRAL semantic triples. A triple is
[subject, relation, object]. Build a reusable general concept graph, NOT a
summary of this particular post or its participants. NEVER use nodes such as
"user", "author", "speaker", "poster", "commenter", "original post",
"comment", "response", "message", or "text". Do not describe who said,
posted, replied, complained, or addressed whom.

Convert message-specific facts into general concepts. For example, prefer
["excessive appearance-based compliments", "can cause", "emotional discomfort"]
to ["user", "quit job", "waitress"], and prefer
["comparative suffering", "can minimize", "another person's distress"]
to a triple about a commenter or comment.

The input may be Italian or English, but EVERY subject, relation, and object
MUST be written in English. Translate concepts into their natural English form;
do not preserve Italian words in triples. Use short, canonical concepts and
expressive natural-language relations. Include only carefully qualified
implicit relations that are reusable beyond this source. Do not add unsupported,
irrelevant, fantastical, or merely associative facts. Do not include confidence,
labels, node types, prose, or any key besides triples.

Return ONLY JSON:
{{"triples":[["subject","relation","object"]]}}'''

    def _expand_prompt(self, text: str, explanation: str, triples: list[Triple]) -> str:
        return f'''Extend this open concept graph by ONE relevant semantic hop.

TEXT:
"""{text}"""

EXPLANATION:
"""{explanation}"""

CURRENT TRIPLES:
{_triples_json(triples)}

Add at most {self.max_triples_per_round} NEW, SOURCE-NEUTRAL triples that make
the implicit meaning easier to explain. Each new triple must connect to a
concept already present. NEVER use post-specific or participant labels such as
user, author, speaker, poster, commenter, post, comment, response, message, or
text. Generalize the situation into reusable concepts and relations. EVERY
subject, relation, and object MUST be in English, even if the original text is
Italian. Prefer cautious causal, social, pragmatic, or enabling relations. Do
not repeat existing triples. Do not invent distant facts, stereotypes, or
entities not supported by ordinary relevant knowledge.
If nothing useful can be added, return an empty list.

Return ONLY JSON:
{{"triples":[["subject","relation","object"]]}}'''

    @staticmethod
    def _normalization_prompt(
        text: str, explanation: str, candidates: list[Triple], existing: list[Triple]
    ) -> str:
        # Existing triples provide vocabulary for merging across messages. A cap
        # keeps the prompt usable for a growing graph; final dedup is exact.
        reference = existing[-150:]
        return f'''Normalize candidate triples for an open concept graph.

TEXT (context only):
"""{text}"""
EXPLANATION (context only):
"""{explanation}"""

CANDIDATE TRIPLES:
{_triples_json(candidates)}

EXISTING GRAPH VOCABULARY (use it when truly equivalent):
{_triples_json(reference)}

Return the candidate triples using one consistent canonical ENGLISH wording for
true synonyms, including equivalent relation phrases. Translate any non-English
candidate term into natural English. Remove duplicates. The output MUST remain
a general, source-neutral concept graph: remove any triple about a user, author,
speaker, poster, commenter, original post, comment, response, message, or text.
Generalize such a triple into a reusable concept only when that can be done
without adding a fact. Keep related but non-equivalent concepts separate: for
example, migrants and asylum seekers, or sinking and death, are not
automatically the same concept. Keep hedging such as "may imply" when the
relation is inferential. Do not add new facts. Do not return the existing
triples unless they are also candidates.

Return ONLY JSON:
{{"triples":[["subject","relation","object"]]}}'''
