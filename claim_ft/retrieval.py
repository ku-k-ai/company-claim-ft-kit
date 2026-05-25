from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Sequence

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .text_utils import truncate_text


@dataclass
class Neighbor:
    id: str
    label: str
    score: float
    claim_excerpt: str


class TfidfRetriever:
    def __init__(self, max_features: int = 200_000):
        self.vectorizer = TfidfVectorizer(
            analyzer="char",
            ngram_range=(2, 5),
            min_df=2,
            max_features=max_features,
            sublinear_tf=True,
            norm="l2",
        )
        self.records: List[Dict[str, Any]] = []
        self.matrix = None

    def fit(self, records: Sequence[Dict[str, Any]]) -> "TfidfRetriever":
        self.records = list(records)
        texts = [str(r.get("claim", "")) for r in self.records]
        self.matrix = self.vectorizer.fit_transform(texts)
        return self

    def search(self, query: str, k: int = 5, exclude_id: str | None = None) -> List[Neighbor]:
        if self.matrix is None:
            raise RuntimeError("Retriever is not fitted")
        q = self.vectorizer.transform([query])
        sims = cosine_similarity(q, self.matrix).ravel()
        order = np.argsort(sims)[::-1]
        out: List[Neighbor] = []
        for idx in order:
            r = self.records[int(idx)]
            if exclude_id is not None and str(r.get("id")) == str(exclude_id):
                continue
            out.append(
                Neighbor(
                    id=str(r.get("id", idx)),
                    label=str(r.get("label", "")),
                    score=float(sims[idx]),
                    claim_excerpt=truncate_text(str(r.get("claim", "")), max_chars=220),
                )
            )
            if len(out) >= k:
                break
        return out


def render_neighbors(neighbors: Sequence[Neighbor]) -> str:
    lines = []
    for i, n in enumerate(neighbors, 1):
        lines.append(f"{i}. id={n.id}, label={n.label}, similarity={n.score:.3f}, claim={n.claim_excerpt}")
    return "\n".join(lines)
