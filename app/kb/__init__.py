"""Knowledge base: material cost table + BM25 retrieval over estimating notes."""
import json
import re
from functools import lru_cache

from rank_bm25 import BM25Okapi

from .. import config


def _tok(s: str):
    return re.findall(r"[a-z0-9²]+", s.lower())


@lru_cache
def materials():
    return json.loads((config.KB_DIR / "materials.json").read_text(encoding="utf-8"))


@lru_cache
def _index():
    text = (config.KB_DIR / "knowledge.md").read_text(encoding="utf-8")
    chunks = []
    for part in re.split(r"\n(?=## )", text):
        if part.startswith("## "):
            title = part.splitlines()[0][3:].strip()
            chunks.append({"source": "knowledge.md", "title": title, "text": part})
    for it in materials()["items"]:
        t = f"{it['name']} ({it['unit']}) tags: {', '.join(it['tags'])}"
        chunks.append({"source": "materials.json", "title": it["id"], "text": t})
    return chunks, BM25Okapi([_tok(c["title"] + " " + c["text"]) for c in chunks])


def search(query: str, k: int = 4, source: str | None = None):
    chunks, bm = _index()
    scores = bm.get_scores(_tok(query))
    order = sorted(range(len(chunks)), key=lambda i: -scores[i])
    out = []
    for i in order:
        if source and chunks[i]["source"] != source:
            continue
        if scores[i] <= 0:
            break
        out.append({**chunks[i], "score": round(float(scores[i]), 2)})
        if len(out) >= k:
            break
    return out


def item(item_id: str):
    for it in materials()["items"]:
        if it["id"] == item_id:
            return it
    raise KeyError(item_id)
