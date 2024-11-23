from __future__ import annotations

import hashlib
import math
from typing import Iterable, List


def _tokens(text: str) -> List[str]:
    return [t.strip().lower() for t in text.split() if t.strip()]


def embed(text: str, dim: int = 256) -> List[float]:
    v = [0.0] * dim
    for tok in _tokens(text):
        idx = int(hashlib.md5(tok.encode("utf-8")).hexdigest(), 16) % dim
        v[idx] += 1.0
    norm = math.sqrt(sum(x * x for x in v))
    return [x / norm for x in v] if norm else v


def cosine(a: Iterable[float], b: Iterable[float]) -> float:
    a_list = list(a)
    b_list = list(b)
    return sum(x * y for x, y in zip(a_list, b_list))
