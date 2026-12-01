import json
import re


def safe_json_load(x):
    """Parse a JSON object from model output. Tolerates code fences, text around the object and trailing commas.
    Returns None if nothing usable is found."""
    if not x:
        return None
    s = re.sub(r"```json|```", "", x).strip()
    candidates = [s]
    i, j = s.find("{"), s.rfind("}")
    if 0 <= i < j:
        candidates.append(s[i:j + 1])
    for c in candidates:
        for fixed in (c, re.sub(r",\s*([}\]])", r"\1", c)):
            try:
                obj = json.loads(fixed)
                if isinstance(obj, dict):
                    return obj
            except Exception:
                pass
    return None
