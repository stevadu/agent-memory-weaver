from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Dict, List

from .vectorizer import cosine, embed


def load_store(path: str) -> Dict[str, object]:
    p = Path(path)
    if not p.exists():
        return {"items": []}
    return json.loads(p.read_text(encoding="utf-8"))


def save_store(store: Dict[str, object], path: str) -> None:
    Path(path).write_text(json.dumps(store, ensure_ascii=False, indent=2), encoding="utf-8")


def _content_signature(text: str, caption: str) -> str:
    return " ".join((text + " " + caption).lower().split())


def _is_near_duplicate(store: Dict[str, object], candidate: Dict[str, object], threshold: float = 0.92) -> bool:
    cvec = candidate["vec"]
    for item in store.get("items", []):
        if cosine(cvec, item["vec"]) >= threshold:
            return True
    return False


def add_item(
    store: Dict[str, object],
    item_id: str,
    text: str,
    tags: List[str] | None = None,
    image_caption: str = "",
    salience: float = 0.5,
    created_at: float | None = None,
) -> Dict[str, object]:
    created = created_at or time.time()
    signature = _content_signature(text, image_caption)
    candidate = {
        "id": item_id,
        "text": text,
        "image_caption": image_caption,
        "tags": tags or [],
        "salience": max(0.0, min(1.0, salience)),
        "created_at": created,
        "signature": signature,
        "vec": embed(signature + " " + " ".join(tags or [])),
    }

    if _is_near_duplicate(store, candidate):
        return {"status": "skipped_duplicate", "item": candidate}

    store.setdefault("items", []).append(candidate)
    return {"status": "added", "item": candidate}


def _recency_weight(age_days: float, half_life_days: float = 30.0) -> float:
    return math.exp(-math.log(2) * age_days / max(half_life_days, 1e-6))


def search(store: Dict[str, object], query: str, top_k: int = 5) -> List[Dict[str, object]]:
    qvec = embed(query)
    now = time.time()
    scored = []
    for item in store.get("items", []):
        age_days = max(0.0, (now - float(item["created_at"])) / 86400.0)
        sim = cosine(qvec, item["vec"])
        recency = _recency_weight(age_days)
        salience = float(item.get("salience", 0.5))
        final = 0.65 * sim + 0.2 * recency + 0.15 * salience
        scored.append({"score": round(final, 6), "age_days": round(age_days, 2), "item": item})

    scored.sort(key=lambda x: x["score"], reverse=True)
    return scored[:top_k]
