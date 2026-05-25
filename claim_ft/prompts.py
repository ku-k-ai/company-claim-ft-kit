from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

from .text_utils import truncate_text


SYSTEM_PROMPT = """あなたは事業会社の特許部門で使う社内請求項分類アシスタントです。
社内の3クラス分類ルールに従って、請求項を分類します。
必ずJSONのみを返してください。余計な前置き、Markdown、コードフェンスは禁止です。
説明は請求項中の根拠表現に結びつけ、過断定を避け、不確実な場合はreview_flagをtrueにしてください。"""


def render_label_rules(label_config: Dict[str, Any]) -> str:
    labels = label_config.get("labels", {}) if label_config else {}
    if not labels:
        return "ラベル定義: 未指定。訓練データのラベル分布から判断する。"
    lines: List[str] = ["ラベル定義:"]
    for code, spec in labels.items():
        if not isinstance(spec, dict):
            lines.append(f"- {code}: {spec}")
            continue
        name = spec.get("name", code)
        desc = spec.get("description", "")
        lines.append(f"- {code} / {name}: {desc}")
        pos = spec.get("positive_cues") or []
        neg = spec.get("negative_cues") or []
        notes = spec.get("reviewer_notes") or []
        if pos:
            lines.append("  - 肯定的手がかり: " + " / ".join(map(str, pos[:5])))
        if neg:
            lines.append("  - 否定的手がかり: " + " / ".join(map(str, neg[:5])))
        if notes:
            lines.append("  - 境界・注意: " + " / ".join(map(str, notes[:5])))
    return "\n".join(lines)


def build_user_prompt(
    claim: str,
    label_config: Optional[Dict[str, Any]] = None,
    neighbor_block: Optional[str] = None,
    max_chars: int = 3500,
) -> str:
    rules = render_label_rules(label_config or {})
    claim = truncate_text(claim, max_chars=max_chars)
    neighbor_text = ""
    if neighbor_block:
        neighbor_text = f"\n\n参考: 類似する過去請求項と社内ラベル\n{neighbor_block}\n"
    return f"""{rules}

出力JSON schema:
{{
  "label": "3クラスのうち1つ",
  "confidence": 0.0から1.0の数値,
  "evidence_phrases": ["請求項中の短い根拠表現"],
  "rationale": "分類理由。1〜4文。請求項中の表現と分類ルールを対応させる。",
  "review_flag": trueまたはfalse
}}

請求項:
{claim}{neighbor_text}"""


def messages_for_training(user_prompt: str, assistant_json: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
            {"role": "assistant", "content": json.dumps(assistant_json, ensure_ascii=False)},
        ]
    }
