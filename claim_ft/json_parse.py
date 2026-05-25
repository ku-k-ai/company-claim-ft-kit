from __future__ import annotations

import json
import re
from typing import Any, Dict, Optional


_JSON_BLOCK_RE = re.compile(r"\{.*\}", re.DOTALL)
_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)


def parse_jsonish(text: str) -> Dict[str, Any]:
    if text is None:
        raise ValueError("Empty text")
    s = str(text).strip()
    fence = _CODE_FENCE_RE.search(s)
    if fence:
        s = fence.group(1).strip()
    try:
        obj = json.loads(s)
        if not isinstance(obj, dict):
            raise ValueError("JSON is not object")
        return obj
    except Exception:
        pass
    m = _JSON_BLOCK_RE.search(s)
    if not m:
        raise ValueError("No JSON object found")
    candidate = m.group(0)
    obj = json.loads(candidate)
    if not isinstance(obj, dict):
        raise ValueError("JSON is not object")
    return obj


def normalize_prediction_obj(obj: Dict[str, Any], labels: list[str] | None = None) -> Dict[str, Any]:
    out = dict(obj)
    if "label" not in out:
        # tolerate predicted_label
        out["label"] = out.get("predicted_label", "")
    out["label"] = str(out.get("label", "")).strip()
    try:
        out["confidence"] = float(out.get("confidence", 0.0))
    except Exception:
        out["confidence"] = 0.0
    out["confidence"] = max(0.0, min(1.0, out["confidence"]))
    ev = out.get("evidence_phrases", [])
    if isinstance(ev, str):
        ev = [x.strip() for x in re.split(r"[|,、\n]", ev) if x.strip()]
    elif not isinstance(ev, list):
        ev = []
    out["evidence_phrases"] = [str(x).strip() for x in ev if str(x).strip()][:8]
    out["rationale"] = str(out.get("rationale", "")).strip()
    rf = out.get("review_flag", False)
    if isinstance(rf, str):
        rf = rf.lower().strip() in {"true", "1", "yes", "y", "要レビュー", "review"}
    out["review_flag"] = bool(rf)
    if labels and out["label"] not in labels:
        # keep raw invalid label; evaluator will count as miss, but mark review.
        out["review_flag"] = True
    return out
