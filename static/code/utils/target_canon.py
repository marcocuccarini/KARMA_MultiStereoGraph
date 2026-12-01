"""Target normalization for the external knowledge graphs.

The dataset targets are dataset-specific labels ("black folks", "jewish folks", "immigrati", "rom_sinti"). The MultiStereoGraph
is keyed on exactly these labels, so the local lookup keeps the original target. Wikidata and ConceptNet are queried in English
with standard concept names, so at step 1 they receive the canonical form returned by canonical_target().

    canonical_target("black folks")   -> "Black people"
    canonical_target("immigrati")     -> "immigrants"
    canonical_target("Not specified") -> None   (no external query)

Resolution order: explicit dictionary (EXPLICIT) -> rules (RULES below) -> the term itself.
normalization/target_canonical.json holds the result for every target of the two test splits, so runs are reproducible and the
mapping can be reviewed or edited by hand; entries in that file take precedence over the rules.
Comma-joined targets ("black folks, asian folks") use their first part for the external graphs.
"""
import json, os, re

_HERE = os.path.dirname(os.path.abspath(__file__))
MAP_FILE = os.path.join(_HERE, "..", "normalization", "target_canonical.json")

EXPLICIT = {
    # English dataset labels
    "black folks": "Black people", "blacks": "Black people", "black people": "Black people", "african folks": "Africans",
    "african": "Africans", "africans": "Africans", "africa": "Africans",
    "jewish folks": "Jewish people", "jews": "Jews", "jewish people": "Jewish people", "holocaust victims": "Holocaust victims",
    "muslim folks": "Muslims", "muslims": "Muslims", "islamic people": "Muslims",
    "arabic folks": "Arabs", "arabs": "Arabs", "asian folks": "Asian people", "latino/latina folks": "Latino people",
    "native american/first nation folks": "Native Americans", "indian folks": "Indians", "mexican folks": "Mexicans",
    "ethiopian folks": "Ethiopians", "white folks": "White people", "whites": "White people", "white": "White people",
    "non-white people": "People of color", "non-white folks": "People of color", "non-whites": "People of color",
    "all non white races": "People of color", "people of color": "People of color",
    "women": "women", "woman": "woman", "men": "men", "gay men": "gay men", "gays": "gay people", "lesbian women": "lesbian women",
    "trans women": "trans women", "trans men": "trans men", "feminists": "feminists", "liberals": "liberals",
    "conservatives": "conservatives", "progressives": "progressivism", "democrats": "Democrats", "leftists": "left-wing politics",
    "illegals": "illegal immigrants", "illegal immigrants": "illegal immigrants", "immigrants": "immigrants",
    "minorities": "minority group", "kids": "children", "babies": "infants", "cops": "police officers", "police": "police officers",
    "overweight/fat folks": "overweight people", "ugly folks": "ugly people", "shorts folks": "short people",
    "old folks": "elderly people", "poor folks": "poor people", "pregnant folks": "pregnant women",
    "physically disabled folks": "people with physical disabilities", "mentally disabled folks": "people with intellectual disabilities",
    "folks with mental illness/disorder": "people with mental illness", "folks with physical illness/disorder": "people with physical illness",
    "christian folks": "Christians", "orphans": "orphans", "veterans": "veterans", "priests": "priests",
    "not specified": None, "no specific group": None,
    # Italian dataset labels
    "immigrati": "immigrants", "rom_sinti": "Romani people", "mussulmani": "Muslims", "minoranza_etnica": "ethnic minority",
    "sinistra": "left-wing politics", "destra": "right-wing politics", "italiani": "Italians", "attivisti": "activists",
    "istituzioni": "institutions", "giornalisti": "journalists", "persone": "people", "bambini": "children", "donne": "women",
    "terroristi": "terrorists", "cristiani": "Christians", "altri_stati": "foreign countries", "giudici": "judges",
    "uomini": "men", "mafiosi": "mafia members", "figli": "children", "ebrei": "Jews",
}

RULES = [  # applied in order to a lower-cased, space-normalized term that is not in EXPLICIT
    (r"_", " "),
    (r"\bfolks\b", "people"),
    (r"\b(\w+)/(\w+)\b", r"\1"),   # "latino/latina" -> "latino": keep the first alternative
]

def _rule_based(term):
    t = term.lower().strip()
    for pat, rep in RULES:
        t = re.sub(pat, rep, t)
    return re.sub(r"\s+", " ", t).strip() or None

_FILE = None

def _file_map():
    global _FILE
    if _FILE is None:
        try:
            _FILE = json.load(open(MAP_FILE, encoding="utf-8"))
        except Exception:
            _FILE = {}
    return _FILE

def canonical_target(term):
    """English concept name to query Wikidata / ConceptNet with, or None when the target names no concrete group."""
    t = (term or "").strip()
    if not t:
        return None
    first = t.split(",")[0].strip()          # comma-joined targets: first part
    key = first.lower()
    fm = _file_map()
    if key in fm:
        return fm[key]
    if key in EXPLICIT:
        return EXPLICIT[key]
    return _rule_based(first)

def build_mapping(targets):
    """Mapping for every target string (used to generate normalization/target_canonical.json)."""
    return {t: canonical_target(t) for t in sorted(set(targets))}
