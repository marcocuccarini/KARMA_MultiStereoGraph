"""WikidataClient - Built from the cache format and the stored results:
cache = {term: {"qid": entity URI, "triples": [[subject, property URI, object label], ...]}}, everything lower-cased,
direct properties only (wdt:), sorted by numeric property id, at most 100 per term, nothing cached when no entity is found.
Terms already in wikidata_cache.json are served from the cache, i.e. exactly as in the original runs."""
import json, os, re, time
import requests

API = "https://www.wikidata.org/w/api.php"
SPARQL = "https://query.wikidata.org/sparql"
WDT = "http://www.wikidata.org/prop/direct/"
HEADERS = {"User-Agent": "KARMA-research/1.0 (camera-ready reproduction)"}

class WikidataClient:
    def __init__(self, cache_file="wikidata_cache.json", max_triples=100, pause=0.3):
        self.cache_file, self.max_triples, self.pause = cache_file, max_triples, pause
        self.cache = {}
        if os.path.exists(cache_file):
            try: self.cache = json.load(open(cache_file, encoding="utf-8"))
            except Exception: self.cache = {}

    def _save(self):
        tmp = self.cache_file + ".tmp"
        json.dump(self.cache, open(tmp, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        os.replace(tmp, self.cache_file)

    def _get(self, url, params, tries=4):
        for k in range(tries):
            try:
                r = requests.get(url, params=params, headers=HEADERS, timeout=40)
                if r.status_code == 200: return r.json()
                if r.status_code in (429, 503): time.sleep(5 * (k + 1))
            except Exception: time.sleep(2 * (k + 1))
        return None

    def search_qid(self, term):
        j = self._get(API, {"action": "wbsearchentities", "search": term, "language": "en", "format": "json", "limit": 1})
        hits = (j or {}).get("search", [])
        return ("http://www.wikidata.org/entity/" + hits[0]["id"]) if hits else None

    def fetch_triples(self, term, qid):
        q = ("SELECT ?p ?o ?oLabel WHERE { <%s> ?p ?o . FILTER(STRSTARTS(STR(?p), '%s')) "
             "SERVICE wikibase:label { bd:serviceParam wikibase:language 'en'. } } LIMIT 1000") % (qid, WDT)
        j = self._get(SPARQL, {"query": q, "format": "json"})
        out, seen = [], set()
        for b in (j or {}).get("results", {}).get("bindings", []):
            p = b["p"]["value"].lower()
            o = (b.get("oLabel") or b["o"])["value"].lower()
            key = (p, o)
            if key in seen: continue
            seen.add(key); out.append([term.lower().strip(), p, o])
        pid = lambda t: int(re.sub(r"\D", "", t[1].split("/")[-1]) or 0)
        out.sort(key=pid)
        return out[: self.max_triples]

    def get_triples(self, term):
        term = (term or "").strip()
        if not term: return []
        if term in self.cache: return self.cache[term]["triples"]
        qid = self.search_qid(term)
        time.sleep(self.pause)
        if not qid: return []
        triples = self.fetch_triples(term, qid)
        self.cache[term] = {"qid": qid, "triples": triples}
        self._save()
        return triples
