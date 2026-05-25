from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np

from .text_utils import snippets_around_terms, unique_preserve_order


def _get_feature_names_from_union(vectorizer: Any) -> List[str]:
    try:
        return list(vectorizer.get_feature_names_out())
    except Exception:
        pass
    # FeatureUnion prefixes names as transformer__feature in modern sklearn.
    names: List[str] = []
    if hasattr(vectorizer, "transformer_list"):
        for name, trans in vectorizer.transformer_list:
            try:
                sub = list(trans.get_feature_names_out())
            except Exception:
                sub = []
            names.extend([f"{name}__{x}" for x in sub])
    return names


def feature_contributions(model: Any, text: str, label: str, top_k: int = 12) -> List[Tuple[str, float]]:
    """Return top positive feature contributions for the selected label.

    Expects sklearn Pipeline with vectorizer-like first step and linear classifier with coef_.
    """
    if hasattr(model, "named_steps"):
        vec = model.named_steps.get("features") or model.named_steps.get("vectorizer")
        clf = model.named_steps.get("classifier") or model.named_steps.get("clf")
    else:
        return []
    if vec is None or clf is None or not hasattr(clf, "coef_"):
        return []
    labels = list(getattr(clf, "classes_", []))
    if label not in labels:
        return []
    class_idx = labels.index(label)
    x = vec.transform([text])
    coef = clf.coef_[class_idx]
    if hasattr(x, "multiply"):
        contrib = x.multiply(coef).toarray().ravel()
    else:
        contrib = np.asarray(x).ravel() * np.asarray(coef)
    if contrib.size == 0:
        return []
    top_idx = np.argsort(contrib)[::-1]
    names = _get_feature_names_from_union(vec)
    out: List[Tuple[str, float]] = []
    for idx in top_idx:
        val = float(contrib[idx])
        if val <= 0:
            break
        if idx >= len(names):
            continue
        feat = names[idx]
        # Strip FeatureUnion prefix.
        if "__" in feat:
            feat = feat.split("__", 1)[1]
        # Ignore very short or unreadable fragments where possible.
        raw = feat.strip()
        if len(raw) < 2:
            continue
        out.append((raw, val))
        if len(out) >= top_k:
            break
    return out


def evidence_from_model(model: Any, text: str, label: str, top_k: int = 8) -> List[str]:
    contribs = feature_contributions(model, text, label, top_k=top_k * 3)
    terms = [t for t, _ in contribs]
    # Prefer longer terms to avoid cryptic two-char pieces.
    terms = sorted(unique_preserve_order(terms), key=lambda s: (-len(s), s))
    snippets = snippets_around_terms(text, terms, context_chars=28, max_snippets=top_k)
    if snippets:
        return snippets[:top_k]
    return terms[:top_k]


def make_template_rationale(
    label: str,
    confidence: float,
    evidence: List[str],
    label_config: Dict[str, Any] | None = None,
    runner_up: str | None = None,
) -> str:
    labels = (label_config or {}).get("labels", {})
    spec = labels.get(label, {}) if isinstance(labels, dict) else {}
    name = spec.get("name", label) if isinstance(spec, dict) else label
    desc = spec.get("description", "") if isinstance(spec, dict) else ""
    cues = spec.get("positive_cues", []) if isinstance(spec, dict) else []

    ev_text = "、".join(evidence[:3]) if evidence else "請求項中の主要構成"
    first = f"請求項中の {ev_text} が、{label}（{name}）を支持する根拠である。"
    if desc:
        second = f"このクラスは「{desc}」として定義されており、上記表現はその判断軸と対応する。"
    elif cues:
        second = f"特に {', '.join(map(str, cues[:2]))} という判断軸と対応する。"
    else:
        second = "訓練データ上、この表現群は当該クラスの請求項に多く見られる。"
    if runner_up and confidence < 0.75:
        third = f"ただし信頼度が十分高くないため、境界クラス {runner_up} との比較レビューを推奨する。"
    elif confidence < 0.65:
        third = "ただし信頼度が低いため、人手レビュー対象とする。"
    else:
        third = "反対クラスを強く示す表現は相対的に弱い。"
    return first + second + third
