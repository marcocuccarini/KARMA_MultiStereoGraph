"""ConceptNetClient - Standard ConceptNet 5 API:
edges of /c/<lang>/<term>; predicate = relation label lower-cased ('AtLocation' -> 'atlocation'); subject/object = the
concept path component (e.g. 'sexual_activity'), as in the stored results. NOTE: the original runs also returned some loosely
related edges that this version cannot reproduce, so ConceptNet evidence is approximate. Responses are cached on disk."""
import json, os, time
import requests

HEADERS = {"User-Agent": "KARMA-research/1.0 (camera-ready reproduction)"}

def _node(n):
    p = (n.get("term") or n.get("@id") or "")
    parts = p.split("/")
    return (parts[3] if p.startswith("/c/") and len(parts) > 3 else (n.get("label") or p)).lower()

class ConceptNetClient:
    def __init__(self, cache_file="conceptnet_cache.json", lang="en", limit=15, base="https://api.conceptnet.io", pause=0.3):
        self.cache_file, self.lang, self.limit, self.base, self.pause = cache_file, lang, limit, base, pause
        self.cache = {}
        if os.path.exists(cache_file):
            try: self.cache = json.load(open(cache_file, encoding="utf-8"))
            except Exception: self.cache = {}

    def _save(self):
        tmp = self.cache_file + ".tmp"
        json.dump(self.cache, open(tmp, "w", encoding="utf-8"), ensure_ascii=False)
        os.replace(tmp, self.cache_file)

    def get_triples(self, term):
        term = (term or "").strip()
        if not term: return []
        key = f"{self.lang}:{term}"
        if key in self.cache: return self.cache[key]
        slug = term.lower().replace(" ", "_")
        out = None
        for k in range(4):
            try:
                r = requests.get(f"{self.base}/c/{self.lang}/{slug}", params={"limit": self.limit}, headers=HEADERS, timeout=40)
                if r.status_code == 200:
                    out = []
                    for e in r.json().get("edges", []):
                        rel = (e.get("rel", {}).get("label") or "").lower().replace(" ", "")
                        if rel: out.append([_node(e["start"]), rel, _node(e["end"])])
                    break
                if r.status_code in (429, 502, 503): time.sleep(5 * (k + 1))
            except Exception: time.sleep(2 * (k + 1))
        time.sleep(self.pause)
        if out is None: return []          # API unreachable: not cached, retried next time
        self.cache[key] = out; self._save()
        return out
