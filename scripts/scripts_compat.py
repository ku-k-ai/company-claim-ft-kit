from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from typing import Any, Dict, List

import numpy as np

from claim_ft.explain import evidence_from_model, make_template_rationale


def predict_records_compat(model: Any, records: List[Dict[str, Any]], model_name: str = "tfidf_logreg") -> List[Dict[str, Any]]:
    texts = [r["claim"] for r in records]
    probs = model.predict_proba(texts)
    classes = list(model.named_steps["classifier"].classes_)
    preds_idx = probs.argmax(axis=1)
    preds: List[Dict[str, Any]] = []
    for r, idx, pr in zip(records, preds_idx, probs):
        label = classes[int(idx)]
        conf = float(pr[int(idx)])
        order = np.argsort(pr)[::-1]
        runner_up = classes[int(order[1])] if len(order) > 1 else None
        evidence = evidence_from_model(model, r["claim"], label, top_k=6)
        rationale = make_template_rationale(label, conf, evidence, label_config=None, runner_up=runner_up)
        preds.append(
            {
                "id": r["id"],
                "label": label,
                "confidence": conf,
                "evidence_phrases": evidence,
                "rationale": rationale,
                "review_flag": bool(conf < 0.7),
                "model_name": model_name,
                "probabilities": {classes[i]: float(pr[i]) for i in range(len(classes))},
            }
        )
    return preds
