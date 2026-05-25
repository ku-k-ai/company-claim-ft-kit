from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any, Dict, List, Optional


@dataclass
class ClaimExample:
    id: str
    claim: str
    label: str
    title: Optional[str] = None
    abstract: Optional[str] = None
    meta: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        if d.get("meta") is None:
            d.pop("meta", None)
        return d


@dataclass
class Prediction:
    id: str
    label: str
    confidence: float
    rationale: str
    evidence_phrases: List[str]
    review_flag: bool
    raw_text: Optional[str] = None
    model_name: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


REQUIRED_OUTPUT_KEYS = {
    "label",
    "confidence",
    "rationale",
    "evidence_phrases",
    "review_flag",
}
