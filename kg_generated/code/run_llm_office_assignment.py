"""Test LLM sul SECONDO problema del progetto: l'assegnazione agli uffici
(colonna `assignment`, finora mai toccata da nessuno script — la nota di
progetto la segna esplicitamente come "non affrontata ancora").

A differenza della classificazione per titolario (colonna `topic`, sempre
single-label), l'assegnazione è MULTI-LABEL: 55 dei 278 documenti di test con
etichetta valida hanno più di un ufficio assegnato contemporaneamente.

--------------------------------------------------------------------------
VERSIONE 3 — backend Ollama, modello reasoning, output vincolato, self-consistency

Cronologia delle versioni precedenti (perché si è arrivati qui):

v1: zero-shot, TUTTI i 65 uffici mostrati in blocco, via `transformers` locale
    (Qwen2.5-3B-Instruct). Risultato: PEGGIO del caso casuale (Jaccard medio
    0.006 su 20 documenti). Troppo difficile senza ancoraggio, e due bug
    tecnici di generazione probabilmente concorrenti (sliding window
    attention non implementata da `sdpa`, attention_mask non esplicita).

v2: introdotta una shortlist di candidati per restringere il catalogo,
    few-shot di default, fix tecnici alla generazione (attn_implementation
    "eager", attention_mask esplicita, parametri di sampling azzerati).
    Due varianti di shortlist testate e misurate:
      - lessicale (testo email vs NOME dell'ufficio): tetto di recall basso,
        43.5% a k=20, appena 50% anche con quasi tutto il catalogo (k=40/65)
        — i nomi degli uffici sono etichette amministrative brevi, poca
        sovrapposizione testuale con le email reali;
      - basata sui PRECEDENTI (stesso principio del KNN aziendale, 76.3% sul
        titolario): per ogni documento di test, unione pesata degli uffici
        assegnati ai documenti di TRAINING più simili. Recall misurata:
        95.3% completa / 99.3% parziale con k=20 candidati su 65. Adottata.

v3 (questa versione), su richiesta esplicita di: modello più grande, via
   Ollama, possibilmente reasoning, tecniche più avanzate:

   - BACKEND OLLAMA invece di `transformers`/torch locale. Chiamate HTTP
     alla REST API di Ollama (http://localhost:11434) usando SOLO la
     libreria standard (`urllib`), senza aggiungere dipendenze Python. Due
     vantaggi concreti oltre alla richiesta esplicita: (1) Ollama esegue
     modelli quantizzati (GGUF), molto più leggeri su CPU di un modello
     fp32 caricato con `transformers` — rende praticabile un modello più
     grande; (2) essendo un processo server separato, aggira del tutto il
     problema incontrato in precedenza con `pyarrow`/policy aziendali di
     Application Control (nessuna libreria ML nativa viene caricata dentro
     il processo Python).
   - MODELLO REASONING: default `qwen3:8b` (Qwen3 supporta la modalità di
     ragionamento nativamente via Ollama). Il parametro `--think` attiva il
     ragionamento esplicito prima della risposta finale (Ollama separa il
     "thinking" dal "content"; solo il secondo viene interpretato come
     risposta, il primo viene comunque salvato in cache per ispezione).
   - OUTPUT VINCOLATO CON JSON SCHEMA: invece di correggere le allucinazioni
     dopo la generazione (fuzzy matching), si vincola la generazione stessa
     con uno schema JSON la cui proprietà "offices" ha `enum` = i nomi
     esatti degli uffici candidati per quel documento. Il modello non può
     produrre un ufficio fuori da quell'elenco: l'allucinazione è prevenuta
     per costruzione, non corretta a posteriori. Il fuzzy matching resta
     comunque come rete di sicurezza per i modelli che non rispettano
     rigidamente lo schema.
   - SELF-CONSISTENCY (--votes N > 1, opzionale): invece di una singola
     generazione greedy, N generazioni indipendenti con temperatura > 0 e
     seed diversi; un ufficio entra nella predizione finale solo se scelto
     in almeno --vote-threshold (default metà) delle generazioni. Costa N
     volte il tempo di generazione — disattivato di default (--votes 1,
     greedy deterministico) perché su CPU il costo può essere proibitivo;
     va attivato consapevolmente.

La shortlist basata sui precedenti (v2) e le metriche multi-label restano
invariate: sono già state misurate e non erano la causa del problema.

--------------------------------------------------------------------------
PULIZIA DATI (invariata dalla v1)

La colonna `assignment` ha due problemi non ancora risolti altrove:
1. Bug di encoding: "Contabilità e Patrimonio" appare come
   "ContabilitÃ  e Patrimonio" (UTF-8 letto come Latin-1) — corretto con un
   round-trip encode/decode.
2. Split ingenuo su virgola SBAGLIATO: almeno un ufficio reale contiene una
   virgola nel nome. Qui si usa un matching greedy contro
   Organizations_PILOTA_AL.xlsx invece dello split su ','.
Un solo documento (id 174044, già noto come corrotto) resta escluso dopo
la pulizia.

--------------------------------------------------------------------------
PREREQUISITI

1. Ollama installato e in esecuzione (icona nella system tray, oppure
   `ollama serve` da terminale).
2. Il modello scaricato almeno una volta:

       ollama pull qwen3:8b

   Per un modello più grande (più lento, verosimilmente più accurato):

       ollama pull qwen3:14b

COMANDI

Test rapido per calibrare i tempi:

    python run_llm_office_assignment.py --limit 20

Run completo (default: qwen3:8b, reasoning attivo, shortlist, few-shot,
output vincolato, nessuna self-consistency):

    python run_llm_office_assignment.py

Modello più grande, self-consistency a 5 voti:

    python run_llm_office_assignment.py --model qwen3:14b --votes 5

Confronto senza reasoning:

    python run_llm_office_assignment.py --no-think

Output in outputs/classification_llm_office_assignment/:
  llm_office_<model_key>_<config>_results.json
  llm_office_<model_key>_<config>_predictions.csv
  llm_office_<model_key>_<config>_report.txt
Cache delle risposte grezze (content + thinking) in
cache/<stesso stem>_raw.jsonl — riprende un run interrotto senza rigenerare.
"""
from __future__ import annotations

import argparse
import csv
import difflib
import io
import json
import os
import random
import re
import time
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path

from openpyxl import load_workbook

# --- Helper autonomi ---------------------------------------------------
# Deliberatamente NON importati da run_semantic_transformer_experiments.py
# (vedi cronologia sopra): quel modulo importa sentence_transformers/torch,
# di cui questa versione non ha più bisogno per la generazione (parla con
# Ollama via HTTP e libreria standard). Le poche funzioni condivise (lettura
# CSV, testo email, split del test set) restano duplicate qui, identiche.

ROOT = Path(os.environ.get("PIPELINE_ROOT", Path(__file__).resolve().parent))
DATASET = ROOT / "data" / "ex_pilota1_AL_estratto.csv"
KNN_RESULTS = ROOT / "data" / "results_1.csv"
CACHE_DIR = ROOT / "cache"
OUTPUT_DIR = ROOT / "outputs" / "classification_llm_office_assignment"

ORGANIZATIONS_CANDIDATES = [
    ROOT / "data" / "Organizations_PILOTA_AL.xlsx",
    ROOT / "Classi" / "Organizations_PILOTA_AL.xlsx",
]

KNOWN_CORRUPT_IDS = {"174044"}  # stessa riga già segnalata nella nota di progetto


def read_csv(path: Path) -> list[dict[str, str]]:
    return list(csv.DictReader(io.StringIO(path.read_text(encoding="utf-8-sig"))))


def load_knn_reference() -> list[dict[str, str]]:
    """Identica a quella di run_semantic_transformer_experiments.py: stesso
    fallback automatico su test1/predictions_initial_models.csv se
    results_1.csv non è presente, per usare lo stesso test set ovunque."""
    if KNN_RESULTS.exists():
        return read_csv(KNN_RESULTS)
    fallback = ROOT / "test1" / "predictions_initial_models.csv"
    if fallback.exists():
        print(
            f"Attenzione: {KNN_RESULTS} non trovato, uso il fallback {fallback}. "
            f"Il top-3 del KNN aziendale non è disponibile in questo file.",
            flush=True,
        )
        rows = read_csv(fallback)
        return [
            {
                "ID": row["id"],
                "ASSIGNMENT": row["true_label"],
                "SUGGESTION": row["knn_prediction"],
                "SUGG0_VALUE": "",
                "SUGG1_VALUE": "",
                "SUGG2_VALUE": "",
            }
            for row in rows
        ]
    raise FileNotFoundError(
        f"Nessun file di risultati KNN trovato né in {KNN_RESULTS} né in {fallback}."
    )


def compact(value: str) -> str:
    return re.sub(r"\s+", " ", value or "").strip()


def document_text(row: dict[str, str]) -> str:
    fields = [
        ("MITTENTE", row.get("sender", "")),
        ("DESTINATARI", row.get("to", "")),
        ("COPIA", row.get("cc", "")),
        ("OGGETTO", row.get("subject", "")),
        ("MESSAGGIO", row.get("content", "")),
        ("ALLEGATI", row.get("attachments_name", "")),
    ]
    fields.extend((f"ALLEGATO_{index}", row.get(f"att{index}_name", "")) for index in range(1, 6))
    return "\n".join(f"{name}: {compact(value)}" for name, value in fields if compact(value))


def pct(value: float) -> str:
    return f"{100 * value:.1f}%"


# --- Caricamento e pulizia -------------------------------------------------


def find_organizations_path() -> Path:
    for path in ORGANIZATIONS_CANDIDATES:
        if path.exists():
            return path
    raise FileNotFoundError(
        "Organizations_PILOTA_AL.xlsx non trovato in "
        + " né in ".join(str(p) for p in ORGANIZATIONS_CANDIDATES)
        + ". Copialo in data/Organizations_PILOTA_AL.xlsx."
    )


def load_organizations() -> list[dict[str, str]]:
    path = find_organizations_path()
    sheet = load_workbook(path, data_only=True, read_only=True)["Organizzazioni"]
    rows = list(sheet.iter_rows(min_row=2, values_only=True))
    orgs = []
    for org_id, name, code, _type, note, _parent_id, parent_name, _parent_code, active in rows:
        if not name:
            continue
        if active != "Si":
            continue
        name = str(name).strip()
        parent_name = str(parent_name).strip() if parent_name else ""
        path_str = f"{parent_name} > {name}" if parent_name else name
        orgs.append(
            {
                "name": name,
                "code": str(code or ""),
                "parent": parent_name,
                "path": path_str,
                "note": str(note).strip() if note else "",
            }
        )
    return orgs


def fix_mojibake(value: str) -> str:
    """Corregge il bug noto 'ContabilitÃ  e Patrimonio' -> 'Contabilità e Patrimonio'
    (testo UTF-8 salvato/riletto come fosse Latin-1)."""
    try:
        return value.encode("latin1").decode("utf-8")
    except (UnicodeDecodeError, UnicodeEncodeError):
        return value


def build_greedy_splitter(org_names: list[str]):
    org_names_sorted = sorted(org_names, key=len, reverse=True)

    def split(raw: str) -> list[str]:
        remaining = raw.strip()
        result: list[str] = []
        while remaining:
            matched = None
            for name in org_names_sorted:
                if remaining.startswith(name):
                    matched = name
                    break
            if matched:
                result.append(matched)
                remaining = remaining[len(matched):].lstrip(", ").strip()
            else:
                if "," in remaining:
                    head, remaining = remaining.split(",", 1)
                    result.append(head.strip())
                    remaining = remaining.strip()
                else:
                    result.append(remaining.strip())
                    remaining = ""
        return result

    return split


def normalise_assignment(raw: str, org_names_set: set[str], splitter) -> tuple[list[str], bool]:
    """Ritorna (lista uffici normalizzati, ha_valori_non_riconosciuti)."""
    if not raw or not raw.strip():
        return [], False
    parts = splitter(fix_mojibake(raw))
    unmatched = [p for p in parts if p not in org_names_set]
    valid = [p for p in parts if p in org_names_set]
    return valid, bool(unmatched)


# --- Split (stesso test set del titolario) ----------------------------------


def build_split(org_names_set: set[str], splitter):
    dataset_rows = read_csv(DATASET)
    knn_rows = load_knn_reference()
    dataset_by_id = {row["id"].strip(): row for row in dataset_rows}

    test_ids_ordered = [row["ID"].strip() for row in knn_rows if row["ID"].strip() in dataset_by_id]
    test_id_set = set(test_ids_ordered)

    train_rows_pool = []
    n_train_empty = 0
    n_train_corrupt = 0
    for row in dataset_rows:
        rid = row["id"].strip()
        if rid in test_id_set or rid in KNOWN_CORRUPT_IDS:
            continue
        offices, has_unmatched = normalise_assignment(row.get("assignment", ""), org_names_set, splitter)
        if not offices and not has_unmatched:
            n_train_empty += 1
            continue
        if has_unmatched:
            n_train_corrupt += 1
            continue
        train_rows_pool.append({"row": row, "offices": offices})

    test_rows = []
    n_test_empty = 0
    n_test_corrupt = 0
    for rid in test_ids_ordered:
        if rid in KNOWN_CORRUPT_IDS:
            n_test_corrupt += 1
            continue
        row = dataset_by_id[rid]
        offices, has_unmatched = normalise_assignment(row.get("assignment", ""), org_names_set, splitter)
        if not offices and not has_unmatched:
            n_test_empty += 1
            continue
        if has_unmatched:
            n_test_corrupt += 1
            continue
        test_rows.append({"row": row, "offices": offices})

    stats = {
        "test_ids_total": len(test_ids_ordered),
        "test_valid": len(test_rows),
        "test_excluded_empty_assignment": n_test_empty,
        "test_excluded_corrupt": n_test_corrupt,
        "train_pool_valid": len(train_rows_pool),
        "train_pool_excluded_empty": n_train_empty,
        "train_pool_excluded_corrupt": n_train_corrupt,
    }
    return train_rows_pool, test_rows, stats


# --- Candidate shortlist: retriever basato sui precedenti (v2, invariato) ---


def build_shortlist_selector(train_pool: list[dict]):
    from sklearn.feature_extraction.text import TfidfVectorizer

    texts = [document_text(item["row"]) for item in train_pool]
    vectorizer = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    matrix = vectorizer.fit_transform(texts)
    return vectorizer, matrix


def shortlist_for_document(
    document: str,
    train_pool: list[dict],
    vectorizer,
    matrix,
    orgs_by_name: dict[str, dict],
    n_neighbors: int,
    k: int,
) -> list[dict[str, str]]:
    from sklearn.metrics.pairwise import cosine_similarity

    doc_vector = vectorizer.transform([document])
    similarities = cosine_similarity(doc_vector, matrix)[0]
    neighbor_order = similarities.argsort()[::-1][:n_neighbors]

    votes: Counter = Counter()
    for idx in neighbor_order:
        weight = float(similarities[idx])
        if weight <= 0:
            continue
        for office in train_pool[idx]["offices"]:
            votes[office] += weight

    document_lower = document.lower()
    literal_names = [name for name in orgs_by_name if name.lower() in document_lower]

    selected_names: list[str] = []
    for name in literal_names:
        if name not in selected_names:
            selected_names.append(name)
    for name, _score in votes.most_common():
        if len(selected_names) >= k:
            break
        if name not in selected_names:
            selected_names.append(name)

    return [orgs_by_name[name] for name in selected_names if name in orgs_by_name]


def candidate_recall_stats(test_rows: list[dict]) -> dict[str, float]:
    n = len(test_rows)
    full = sum(1 for item in test_rows if set(item["offices"]) <= set(o["name"] for o in item["shortlist"]))
    any_hit = sum(1 for item in test_rows if set(item["offices"]) & set(o["name"] for o in item["shortlist"]))
    return {"full_recall": full / n if n else 0.0, "any_recall": any_hit / n if n else 0.0}


# --- Ollama: connessione, schema vincolato, chiamata --------------------


def ollama_list_models(host: str) -> list[str]:
    try:
        with urllib.request.urlopen(f"{host}/api/tags", timeout=10) as response:
            body = json.loads(response.read().decode("utf-8"))
        return [m.get("name", "") for m in body.get("models", [])]
    except (urllib.error.URLError, OSError) as exc:
        raise RuntimeError(
            f"Impossibile contattare Ollama su {host}. Verifica che sia in esecuzione "
            f"(comando 'ollama serve', o apri l'app Ollama). Dettaglio: {exc}"
        ) from exc


def ensure_model_available(host: str, model: str) -> None:
    installed = ollama_list_models(host)
    bare_names = {name.split(":")[0] for name in installed}
    if model in installed or model.split(":")[0] in bare_names and ":" not in model:
        return
    raise RuntimeError(
        f"Il modello '{model}' non risulta scaricato in Ollama (modelli disponibili: "
        f"{', '.join(installed) if installed else 'nessuno'}). Scaricalo con:\n\n    ollama pull {model}\n"
    )


def build_office_schema(candidate_names: list[str]) -> dict:
    """Schema JSON che VINCOLA l'output: 'offices' può contenere solo stringhe
    prese dall'elenco `candidate_names` (enum). Il modello non può inventare
    un ufficio fuori da questo elenco — non è più una correzione a
    posteriori (fuzzy matching), è impedito dalla decodifica vincolata."""
    return {
        "type": "object",
        "properties": {
            "offices": {
                "type": "array",
                "items": {"type": "string", "enum": candidate_names},
            }
        },
        "required": ["offices"],
    }


def _ollama_chat_once(
    host: str,
    model: str,
    messages: list[dict[str, str]],
    format_schema: dict,
    think: bool,
    temperature: float,
    seed: int,
    timeout: int,
) -> tuple[str, str | None]:
    """Un solo tentativo, nessun retry. Vedi ollama_chat() per la versione robusta."""
    payload = {
        "model": model,
        "messages": messages,
        "stream": False,
        "format": format_schema,
        "options": {"temperature": temperature, "seed": seed},
        "think": think,
    }
    data = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        f"{host}/api/chat", data=data, headers={"Content-Type": "application/json"}, method="POST"
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        error_body = exc.read().decode("utf-8", errors="replace")
        if think and ("think" in error_body.lower() or exc.code == 400):
            # Alcuni modelli non supportano il reasoning: ritenta senza 'think'.
            payload.pop("think", None)
            data = json.dumps(payload).encode("utf-8")
            request = urllib.request.Request(
                f"{host}/api/chat", data=data, headers={"Content-Type": "application/json"}, method="POST"
            )
            with urllib.request.urlopen(request, timeout=timeout) as response:
                body = json.loads(response.read().decode("utf-8"))
        else:
            raise RuntimeError(f"Ollama ha risposto con errore HTTP {exc.code}: {error_body}") from exc

    message = body.get("message", {}) or {}
    return message.get("content", "") or "", message.get("thinking")


def ollama_chat(
    host: str,
    model: str,
    messages: list[dict[str, str]],
    format_schema: dict,
    think: bool,
    temperature: float,
    seed: int,
    timeout: int,
    max_retries: int = 3,
    retry_backoff: float = 5.0,
) -> tuple[str, str | None]:
    """Come _ollama_chat_once, ma con retry automatico e timeout crescente.

    Un run lungo (centinaia di documenti, modello reasoning) può incontrare un
    singolo timeout o errore di rete transitorio — visto in pratica dopo
    100/258 generazioni riuscite. Prima questo faceva crashare l'intero
    script, perdendo la possibilità di continuare (anche se la cache delle
    generazioni già fatte restava valida). Ora si ritenta fino a
    `max_retries` volte, con backoff esponenziale e timeout via via più
    lungo (un timeout può segnalare che il modello ha semplicemente
    impiegato più tempo del previsto su quel documento specifico, non un
    guasto permanente)."""
    last_exc: Exception | None = None
    for attempt in range(1, max_retries + 1):
        attempt_timeout = int(timeout * (1.5 ** (attempt - 1)))
        try:
            return _ollama_chat_once(host, model, messages, format_schema, think, temperature, seed, attempt_timeout)
        except (TimeoutError, ConnectionResetError, ConnectionAbortedError, urllib.error.URLError, OSError) as exc:
            last_exc = exc
            if attempt < max_retries:
                wait = retry_backoff * attempt
                print(
                    f"    [tentativo {attempt}/{max_retries} fallito ({exc.__class__.__name__}: {exc}), "
                    f"riprovo tra {wait:.0f}s con timeout {int(timeout * (1.5 ** attempt))}s...]",
                    flush=True,
                )
                time.sleep(wait)
            else:
                break
    raise RuntimeError(
        f"Impossibile ottenere una risposta da Ollama su {host} dopo {max_retries} tentativi. "
        f"Ultimo errore: {last_exc.__class__.__name__}: {last_exc}"
    ) from last_exc


# --- Prompt ------------------------------------------------------------


SYSTEM_TEMPLATE = """Sei un assistente che smista email e PEC aziendali agli uffici interni competenti di un'azienda ospedaliera.

Ti viene fornito il testo di un documento e un elenco di uffici CANDIDATI (i più plausibili per questo documento specifico, non l'elenco completo dell'azienda). Un documento può competere a UNO O PIÙ uffici contemporaneamente, oppure a nessuno se nessun candidato è pertinente.

Ragiona con attenzione su mittente, destinatari, oggetto e contenuto prima di rispondere. La tua risposta finale deve essere un oggetto JSON con una proprietà "offices": un array degli uffici scelti fra i candidati elencati sotto (array vuoto se nessuno è pertinente).

ELENCO UFFICI CANDIDATI PER QUESTO DOCUMENTO (gerarchia: genitore > ufficio, quando presente):
{catalog}
"""


def build_catalog_text(orgs: list[dict[str, str]]) -> str:
    return "\n".join(f"- {org['path']}" for org in orgs)


def build_few_shot_block(examples: list[dict]) -> str:
    blocks = []
    for example in examples:
        text = document_text(example["row"])
        answer = json.dumps({"offices": example["offices"]}, ensure_ascii=False)
        blocks.append(
            f"ESEMPIO (dimostra solo il formato/stile della risposta; l'ufficio scelto qui "
            f"potrebbe non comparire nell'elenco candidati del documento reale più sotto)\n"
            f"Documento:\n{text}\n\nRisposta corretta: {answer}"
        )
    return "\n\n".join(blocks)


def build_messages(system_text: str, few_shot_text: str, document: str) -> list[dict[str, str]]:
    user_parts = []
    if few_shot_text:
        user_parts.append(few_shot_text)
        user_parts.append("---\nOra classifica questo nuovo documento, usando SOLO l'elenco candidati del system prompt.\n---")
    user_parts.append(f"Documento:\n{document}")
    return [
        {"role": "system", "content": system_text},
        {"role": "user", "content": "\n\n".join(user_parts)},
    ]


# --- Parsing e matching dell'output del modello -----------------------


def parse_office_list(raw_output: str) -> list[str]:
    """Parser di riserva per output che non rispettano lo schema vincolato
    (un modello che lo ignora del tutto, o un fallback senza 'format')."""
    match = re.search(r"\{.*\}", raw_output, flags=re.DOTALL)
    if match:
        try:
            obj = json.loads(match.group(0))
            if isinstance(obj, dict) and isinstance(obj.get("offices"), list):
                return [str(item).strip() for item in obj["offices"] if str(item).strip()]
        except (json.JSONDecodeError, TypeError):
            pass
    match = re.search(r"\[.*\]", raw_output, flags=re.DOTALL)
    if match:
        try:
            parsed = json.loads(match.group(0))
            if isinstance(parsed, list):
                return [str(item).strip() for item in parsed if str(item).strip()]
        except (json.JSONDecodeError, TypeError):
            pass
    quoted = re.findall(r'"([^"]+)"', raw_output)
    return [q.strip() for q in quoted if q.strip()]


def match_predictions_to_catalog(
    predicted_raw: list[str], org_names: list[str], org_names_lower: dict[str, str], fuzzy_cutoff: float
) -> tuple[list[str], list[str], int]:
    """Rete di sicurezza per i (rari, con lo schema vincolato) casi in cui il
    modello non rispetta l'enum. Ritorna (uffici validi deduplicati,
    predizioni scartate come allucinazione, n corrette via fuzzy match)."""
    matched: list[str] = []
    dropped: list[str] = []
    n_fuzzy = 0
    for item in predicted_raw:
        key = item.strip()
        if not key:
            continue
        lower = key.lower()
        if lower in org_names_lower:
            canonical = org_names_lower[lower]
            if canonical not in matched:
                matched.append(canonical)
            continue
        close = difflib.get_close_matches(key, org_names, n=1, cutoff=fuzzy_cutoff)
        if close:
            canonical = close[0]
            if canonical not in matched:
                matched.append(canonical)
                n_fuzzy += 1
            continue
        dropped.append(key)
    return matched, dropped, n_fuzzy


# --- Metriche multi-label -----------------------------------------------


def multilabel_metrics(y_true: list[list[str]], y_pred: list[list[str]]) -> dict[str, float]:
    n = len(y_true)
    exact_matches = 0
    jaccards = []
    tp_total = fp_total = fn_total = 0
    per_office_tp: Counter = Counter()
    per_office_fp: Counter = Counter()
    per_office_fn: Counter = Counter()

    for true_set, pred_set in zip(y_true, y_pred):
        true_s, pred_s = set(true_set), set(pred_set)
        if true_s == pred_s:
            exact_matches += 1
        union = true_s | pred_s
        jaccards.append(len(true_s & pred_s) / len(union) if union else 1.0)

        tp = true_s & pred_s
        fp = pred_s - true_s
        fn = true_s - pred_s
        tp_total += len(tp)
        fp_total += len(fp)
        fn_total += len(fn)
        for office in tp:
            per_office_tp[office] += 1
        for office in fp:
            per_office_fp[office] += 1
        for office in fn:
            per_office_fn[office] += 1

    micro_precision = tp_total / (tp_total + fp_total) if (tp_total + fp_total) else 0.0
    micro_recall = tp_total / (tp_total + fn_total) if (tp_total + fn_total) else 0.0
    micro_f1 = (
        2 * micro_precision * micro_recall / (micro_precision + micro_recall)
        if (micro_precision + micro_recall)
        else 0.0
    )

    offices = set(per_office_tp) | set(per_office_fp) | set(per_office_fn)
    per_office_f1 = []
    for office in offices:
        tp_o = per_office_tp[office]
        fp_o = per_office_fp[office]
        fn_o = per_office_fn[office]
        precision_o = tp_o / (tp_o + fp_o) if (tp_o + fp_o) else 0.0
        recall_o = tp_o / (tp_o + fn_o) if (tp_o + fn_o) else 0.0
        f1_o = 2 * precision_o * recall_o / (precision_o + recall_o) if (precision_o + recall_o) else 0.0
        per_office_f1.append(f1_o)
    macro_f1 = sum(per_office_f1) / len(per_office_f1) if per_office_f1 else 0.0

    return {
        "exact_match_accuracy": exact_matches / n if n else 0.0,
        "mean_jaccard": sum(jaccards) / n if n else 0.0,
        "micro_precision": micro_precision,
        "micro_recall": micro_recall,
        "micro_f1": micro_f1,
        "macro_f1": macro_f1,
        "n_documents": n,
        "n_distinct_offices_involved": len(offices),
    }


# --- Main -----------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="qwen3:8b", help="Tag del modello Ollama (deve essere già scaricato con 'ollama pull').")
    parser.add_argument("--model-key", default=None, help="Default: derivato dal nome del modello.")
    parser.add_argument("--ollama-host", default="http://localhost:11434")
    parser.add_argument("--think", dest="think", action="store_true", default=True, help="Attiva il ragionamento esplicito del modello (default: attivo).")
    parser.add_argument("--no-think", dest="think", action="store_false")
    parser.add_argument("--votes", type=int, default=1, help="Generazioni indipendenti per documento (self-consistency). 1 = greedy deterministico.")
    parser.add_argument("--vote-threshold", type=float, default=0.5, help="Frazione minima di voti perché un ufficio sia incluso (con --votes > 1).")
    parser.add_argument("--vote-temperature", type=float, default=0.7, help="Temperatura usata quando --votes > 1.")
    parser.add_argument("--shots", type=int, default=3, help="Numero di esempi few-shot (0 = zero-shot).")
    parser.add_argument("--limit", type=int, default=None, help="Limita il test a N documenti (per un run di prova).")
    parser.add_argument("--fuzzy-cutoff", type=float, default=0.75)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--candidates-k", type=int, default=20, help="Numero di uffici candidati mostrati all'LLM per documento.")
    parser.add_argument("--shortlist-neighbors", type=int, default=30, help="Numero di documenti di training più simili usati per votare gli uffici candidati.")
    parser.add_argument("--no-shortlist", action="store_true", help="Mostra il catalogo intero (65 uffici) invece della shortlist.")
    parser.add_argument("--request-timeout", type=int, default=600, help="Timeout base (secondi) per ogni chiamata a Ollama; cresce a ogni retry.")
    parser.add_argument("--max-retries", type=int, default=3, help="Tentativi per documento prima di segnarlo come fallito e proseguire con gli altri.")
    parser.add_argument("--retry-backoff", type=float, default=5.0, help="Attesa base (secondi) fra un retry e l'altro, cresce linearmente.")
    parser.add_argument("--force-regenerate", action="store_true", help="Ignora la cache e rigenera tutte le risposte.")
    args = parser.parse_args()

    model_key = args.model_key or re.sub(r"[^a-zA-Z0-9]+", "_", args.model).strip("_").lower()
    cand_tag = "all" if args.no_shortlist else str(args.candidates_k)
    think_tag = "think" if args.think else "nothink"
    votes_tag = f"v{args.votes}" if args.votes > 1 else "greedy"
    stem = f"llm_office_{model_key}_shots{args.shots}_cand{cand_tag}_{think_tag}_{votes_tag}"

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Verifico che Ollama sia raggiungibile su {args.ollama_host} e che '{args.model}' sia scaricato...", flush=True)
    ensure_model_available(args.ollama_host, args.model)
    print("  OK.", flush=True)

    print("Carico elenco uffici (Organizations_PILOTA_AL.xlsx)...", flush=True)
    orgs = load_organizations()
    org_names = [o["name"] for o in orgs]
    org_names_set = set(org_names)
    org_names_lower = {name.lower(): name for name in org_names}
    splitter = build_greedy_splitter(org_names)
    print(f"  {len(orgs)} uffici attivi caricati.", flush=True)

    print("Costruisco lo split (stesso test set del titolario)...", flush=True)
    train_pool, test_rows, stats = build_split(org_names_set, splitter)
    print(
        f"  Test set titolario: {stats['test_ids_total']} documenti totali -> "
        f"{stats['test_valid']} con assegnazione valida "
        f"({stats['test_excluded_empty_assignment']} senza assegnazione, "
        f"{stats['test_excluded_corrupt']} esclusi come corrotti/non riconosciuti).",
        flush=True,
    )
    print(f"  Pool di training disponibile per few-shot/shortlist: {len(train_pool)} documenti.", flush=True)

    if args.limit:
        test_rows = test_rows[: args.limit]
        print(f"  --limit attivo: uso solo i primi {len(test_rows)} documenti di test.", flush=True)

    # --- Shortlist per documento (o catalogo intero) ---
    if args.no_shortlist:
        for item in test_rows:
            item["shortlist"] = orgs
        print("  Shortlist disattivata: ogni documento vede il catalogo intero (65 uffici).", flush=True)
    else:
        if not train_pool:
            raise RuntimeError(
                "Nessun documento di training disponibile per costruire la shortlist basata sui precedenti. "
                "Usa --no-shortlist per il catalogo intero."
            )
        print(
            f"  Costruisco la shortlist basata sui precedenti "
            f"(top {args.candidates_k} uffici, votati dai {args.shortlist_neighbors} documenti di training più simili)...",
            flush=True,
        )
        orgs_by_name = {o["name"]: o for o in orgs}
        vectorizer, matrix = build_shortlist_selector(train_pool)
        for item in test_rows:
            item["shortlist"] = shortlist_for_document(
                document_text(item["row"]),
                train_pool,
                vectorizer,
                matrix,
                orgs_by_name,
                args.shortlist_neighbors,
                args.candidates_k,
            )
        recall = candidate_recall_stats(test_rows)
        print(
            f"  Candidate recall (limite teorico prima di generare): "
            f"insieme completo nella shortlist {pct(recall['full_recall'])}, "
            f"almeno un ufficio corretto nella shortlist {pct(recall['any_recall'])}.",
            flush=True,
        )

    few_shot_text = ""
    if args.shots > 0:
        rng = random.Random(args.seed)
        examples = rng.sample(train_pool, min(args.shots, len(train_pool)))
        few_shot_text = build_few_shot_block(examples)
        print(f"  Few-shot: {len(examples)} esempi campionati dal training (seed={args.seed}).", flush=True)

    # --- Cache: chiave per (documento, voto) così --votes > 1 è riprendibile ---
    cache_path = CACHE_DIR / f"{stem}_raw.jsonl"
    cache: dict[str, dict] = {}
    if cache_path.exists() and not args.force_regenerate:
        for line in cache_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            entry = json.loads(line)
            cache[f"{entry['id']}#{entry['vote']}"] = entry
        n_cached_docs = len({entry["id"] for entry in cache.values()})
        print(f"  Cache trovata: {len(cache)} generazioni ({n_cached_docs} documenti) già presenti, verranno riusate.", flush=True)

    to_generate = [
        (item, vote_index)
        for item in test_rows
        for vote_index in range(args.votes)
        if f"{item['row']['id'].strip()}#{vote_index}" not in cache
    ]

    if to_generate:
        print(
            f"Genero {len(to_generate)} risposte mancanti (modello '{args.model}' via Ollama, "
            f"reasoning {'attivo' if args.think else 'disattivato'}, {args.votes} voto/i per documento)...",
            flush=True,
        )
        print(
            "Attenzione: un modello reasoning più grande via Ollama è più lento di un piccolo modello "
            "'istruzione diretta'. Se i tempi non sono sostenibili, interrompi (le generazioni già fatte "
            "restano in cache, si riparte da dove ci si era fermati) e rilancia con --limit più basso, "
            "--no-think, o un modello --model più piccolo per calibrare.",
            flush=True,
        )

        cache_file = cache_path.open("a", encoding="utf-8")
        start = time.time()
        failed_ids: list[str] = []
        for index, (item, vote_index) in enumerate(to_generate, start=1):
            document = document_text(item["row"])
            candidate_names = [o["name"] for o in item["shortlist"]]
            catalog_text = build_catalog_text(item["shortlist"])
            system_text = SYSTEM_TEMPLATE.format(catalog=catalog_text)
            messages = build_messages(system_text, few_shot_text, document)
            schema = build_office_schema(candidate_names)
            temperature = 0.0 if args.votes == 1 else args.vote_temperature
            doc_id = item["row"]["id"].strip()

            try:
                content, thinking = ollama_chat(
                    args.ollama_host,
                    args.model,
                    messages,
                    schema,
                    args.think,
                    temperature,
                    args.seed + vote_index,
                    args.request_timeout,
                    args.max_retries,
                    args.retry_backoff,
                )
                error = None
            except RuntimeError as exc:
                # Documento segnato come fallito dopo tutti i retry: si prosegue con
                # gli altri invece di perdere il resto del run (la cache di ciò che
                # ha funzionato finora resta comunque valida e riutilizzabile).
                content, thinking, error = "", None, str(exc)
                failed_ids.append(f"{doc_id}#{vote_index}")
                print(f"    [documento {doc_id} voto {vote_index}: FALLITO dopo tutti i retry, salto e proseguo: {error}]", flush=True)

            entry = {"id": doc_id, "vote": vote_index, "content": content, "thinking": thinking, "error": error}
            cache[f"{doc_id}#{vote_index}"] = entry
            cache_file.write(json.dumps(entry, ensure_ascii=False) + "\n")
            cache_file.flush()

            if index % 5 == 0 or index == len(to_generate):
                elapsed = time.time() - start
                rate = elapsed / index
                remaining = rate * (len(to_generate) - index)
                print(
                    f"  {index}/{len(to_generate)} generati "
                    f"({elapsed / 60:.1f} min trascorsi, ~{remaining / 60:.1f} min rimanenti"
                    f"{f', {len(failed_ids)} falliti' if failed_ids else ''})",
                    flush=True,
                )
        cache_file.close()
        if failed_ids:
            print(
                f"  Attenzione: {len(failed_ids)} generazioni fallite anche dopo {args.max_retries} tentativi "
                f"(trattate come 'nessun ufficio scelto' nelle metriche finali): {', '.join(failed_ids[:10])}"
                f"{' ...' if len(failed_ids) > 10 else ''}",
                flush=True,
            )
    else:
        print("Tutte le risposte sono già in cache, nessuna generazione necessaria.", flush=True)

    print("Interpreto le risposte, aggrego i voti e confronto con l'elenco ufficiale degli uffici...", flush=True)
    y_true: list[list[str]] = []
    y_pred: list[list[str]] = []
    all_dropped: list[str] = []
    n_fuzzy_total = 0
    prediction_rows = []

    for item in test_rows:
        doc_id = item["row"]["id"].strip()
        vote_office_sets: list[list[str]] = []
        vote_dropped: list[str] = []
        vote_fuzzy = 0
        for vote_index in range(args.votes):
            entry = cache.get(f"{doc_id}#{vote_index}", {"content": ""})
            predicted_raw = parse_office_list(entry.get("content", ""))
            matched, dropped, n_fuzzy = match_predictions_to_catalog(
                predicted_raw, org_names, org_names_lower, args.fuzzy_cutoff
            )
            vote_office_sets.append(matched)
            vote_dropped.extend(dropped)
            vote_fuzzy += n_fuzzy

        all_dropped.extend(vote_dropped)
        n_fuzzy_total += vote_fuzzy

        if args.votes == 1:
            final_offices = vote_office_sets[0]
        else:
            office_votes: Counter = Counter()
            for offices in vote_office_sets:
                for office in set(offices):
                    office_votes[office] += 1
            final_offices = [
                office for office, count in office_votes.items() if count / args.votes >= args.vote_threshold
            ]

        true_offices = item["offices"]
        y_true.append(true_offices)
        y_pred.append(final_offices)

        true_set, pred_set = set(true_offices), set(final_offices)
        exact = true_set == pred_set
        union = true_set | pred_set
        jaccard = len(true_set & pred_set) / len(union) if union else 1.0
        prediction_rows.append(
            {
                "id": doc_id,
                "true_offices": true_offices,
                "predicted_offices": final_offices,
                "vote_office_sets": vote_office_sets,
                "exact_match": exact,
                "jaccard": jaccard,
                "dropped_hallucinated": vote_dropped,
            }
        )

    metrics = multilabel_metrics(y_true, y_pred)
    recall = candidate_recall_stats(test_rows)
    n_total_predictions = sum(len(p["predicted_offices"]) for p in prediction_rows) + len(all_dropped)
    hallucination_rate = len(all_dropped) / n_total_predictions if n_total_predictions else 0.0

    # --- Output CSV ---
    predictions_path = OUTPUT_DIR / f"{stem}_predictions.csv"
    with predictions_path.open("w", encoding="utf-8", newline="") as f:
        f.write("id,true_offices,predicted_offices,exact_match,jaccard,dropped_hallucinated\n")
        for row in prediction_rows:
            true_str = "|".join(row["true_offices"])
            pred_str = "|".join(row["predicted_offices"])
            dropped_str = "|".join(row["dropped_hallucinated"])
            f.write(f'"{true_str}","{pred_str}",{row["exact_match"]},{row["jaccard"]:.4f},"{dropped_str}"\n')

    # --- Output JSON ---
    results = {
        "config": {
            "backend": "ollama",
            "model": args.model,
            "model_key": model_key,
            "ollama_host": args.ollama_host,
            "think": args.think,
            "votes": args.votes,
            "vote_threshold": args.vote_threshold if args.votes > 1 else None,
            "shots": args.shots,
            "fuzzy_cutoff": args.fuzzy_cutoff,
            "seed": args.seed,
            "candidates_k": None if args.no_shortlist else args.candidates_k,
            "shortlist_neighbors": None if args.no_shortlist else args.shortlist_neighbors,
        },
        "protocol": {
            "task": "assegnazione agli uffici (colonna assignment, multi-label)",
            "test_set": "stesso test set del titolario (results_1.csv / fallback)",
            "no_existing_baseline": True,
            **stats,
            "n_test_documents_evaluated": len(test_rows),
        },
        "candidate_recall": recall,
        "metrics": metrics,
        "hallucination": {
            "n_dropped_predictions": len(all_dropped),
            "n_fuzzy_matched_predictions": n_fuzzy_total,
            "hallucination_rate": hallucination_rate,
            "note": "Con lo schema JSON vincolato (enum sui candidati) queste dovrebbero essere ~0: la rete "
            "di sicurezza (fuzzy match) copre solo i modelli che non rispettano rigidamente lo schema.",
            "example_dropped_values": list(dict.fromkeys(all_dropped))[:20],
        },
    }
    results_path = OUTPUT_DIR / f"{stem}_results.json"
    results_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    # --- Report ---
    report_lines = [
        "TEST LLM SULL'ASSEGNAZIONE AGLI UFFICI (multi-label, Ollama, output vincolato)",
        "",
        f"Modello: {args.model} (via Ollama, {args.ollama_host})",
        f"Reasoning (think): {'attivo' if args.think else 'disattivato'}",
        f"Self-consistency: {'disattivata (1 generazione greedy)' if args.votes == 1 else f'{args.votes} voti, soglia {args.vote_threshold}'}",
        f"Shots: {args.shots} ({'zero-shot' if args.shots == 0 else f'{args.shots} esempi few-shot'})",
        f"Shortlist candidati: {'disattivata (catalogo intero, 65 uffici)' if args.no_shortlist else f'top {args.candidates_k} per documento, votati dai {args.shortlist_neighbors} precedenti più simili'}",
        "Output vincolato con JSON schema (enum sui nomi degli uffici candidati): sì.",
        "",
        "PROTOCOLLO",
        "- Task mai affrontato prima in questo progetto: nessuna baseline esistente per l'assegnazione.",
        "- Stesso test set (ID) del titolario, ristretto ai documenti con assegnazione valida e non corrotta.",
        f"- Test set titolario: {stats['test_ids_total']} documenti totali.",
        f"- Esclusi perché senza assegnazione: {stats['test_excluded_empty_assignment']}.",
        f"- Esclusi perché corrotti/non riconducibili a un ufficio noto: {stats['test_excluded_corrupt']}.",
        f"- Documenti effettivamente valutati: {len(test_rows)}.",
        "",
        "CANDIDATE RECALL (limite teorico imposto dalla shortlist, prima di qualunque errore dell'LLM)",
        f"- Insieme di uffici veri interamente dentro la shortlist: {pct(recall['full_recall'])}.",
        f"- Almeno un ufficio vero dentro la shortlist: {pct(recall['any_recall'])}.",
        "",
        "RISULTATI (metriche multi-label)",
        f"- Exact match (insieme predetto identico all'insieme reale): {pct(metrics['exact_match_accuracy'])}.",
        f"- Jaccard medio: {metrics['mean_jaccard']:.3f}.",
        f"- Micro-F1: {metrics['micro_f1']:.3f} (precisione {metrics['micro_precision']:.3f}, richiamo {metrics['micro_recall']:.3f}).",
        f"- Macro-F1 (media sugli uffici realmente coinvolti): {metrics['macro_f1']:.3f}.",
        "",
        "AFFIDABILITÀ DELL'OUTPUT",
        f"- Predizioni scartate perché non corrispondono a nessun ufficio reale (allucinazioni): {len(all_dropped)} "
        f"({pct(hallucination_rate)} di tutte le predizioni grezze). Con lo schema vincolato dovrebbero essere ~0.",
        f"- Predizioni recuperate con corrispondenza approssimata (fuzzy match, cutoff={args.fuzzy_cutoff}): {n_fuzzy_total}.",
    ]
    report_path = OUTPUT_DIR / f"{stem}_report.txt"
    report_path.write_text("\n".join(report_lines), encoding="utf-8")

    print("\n".join(report_lines))
    print(f"\nOutput scritto in: {OUTPUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
