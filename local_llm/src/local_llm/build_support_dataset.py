from __future__ import annotations

import argparse
import json
import random
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

from local_llm.constants import DEFAULT_SYSTEM_PROMPT


JSON_RULE = (
    "JSONで返す場合は、余計な前置きやMarkdownを出さず、"
    "product、intent、severity、checks、next_actions、needs_clarificationだけを含めてください。"
)


def _load_assets(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _load_holdout_questions(path: Path | None) -> list[str]:
    if path is None or not path.exists():
        return []

    questions: list[str] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            questions.append(json.loads(line)["question"])
    return questions


def _messages(instruction: str, response: str) -> dict[str, Any]:
    return {
        "messages": [
            {"role": "system", "content": DEFAULT_SYSTEM_PROMPT},
            {"role": "user", "content": instruction},
            {"role": "assistant", "content": response},
        ]
    }


def _user_message(example: dict[str, Any]) -> str:
    for message in example["messages"]:
        if message["role"] == "user":
            return message["content"]
    return ""


def _normalize(text: str) -> str:
    return "".join(ch.lower() for ch in text if not ch.isspace())


def _char_ngrams(text: str, n: int = 3) -> set[str]:
    normalized = _normalize(text)
    if len(normalized) < n:
        return {normalized} if normalized else set()
    return {normalized[idx : idx + n] for idx in range(len(normalized) - n + 1)}


def _jaccard(left: set[str], right: set[str]) -> float:
    if not left and not right:
        return 1.0
    if not left or not right:
        return 0.0
    return len(left & right) / len(left | right)


def _similarity(left: str, right: str) -> tuple[float, float]:
    left_norm = _normalize(left)
    right_norm = _normalize(right)
    sequence_ratio = SequenceMatcher(None, left_norm, right_norm).ratio()
    ngram_jaccard = _jaccard(_char_ngrams(left_norm), _char_ngrams(right_norm))
    return sequence_ratio, ngram_jaccard


def _filter_holdout_neighbors(
    examples: list[dict[str, Any]],
    holdout_questions: list[str],
    max_sequence_ratio: float,
    max_ngram_jaccard: float,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if not holdout_questions:
        return examples, []

    kept: list[dict[str, Any]] = []
    removed: list[dict[str, Any]] = []
    for example in examples:
        question = _user_message(example)
        nearest = {
            "sequence_ratio": 0.0,
            "ngram_jaccard": 0.0,
            "holdout_question": "",
        }
        for holdout_question in holdout_questions:
            sequence_ratio, ngram_jaccard = _similarity(question, holdout_question)
            if (sequence_ratio, ngram_jaccard) > (
                nearest["sequence_ratio"],
                nearest["ngram_jaccard"],
            ):
                nearest = {
                    "sequence_ratio": sequence_ratio,
                    "ngram_jaccard": ngram_jaccard,
                    "holdout_question": holdout_question,
                }

        if (
            nearest["sequence_ratio"] >= max_sequence_ratio
            or nearest["ngram_jaccard"] >= max_ngram_jaccard
        ):
            removed.append({"question": question, **nearest})
        else:
            kept.append(example)

    return kept, removed


def _compact_list(items: list[str], limit: int = 5) -> str:
    return "、".join(items[:limit])


def _steps_response(product: dict[str, Any], issue: dict[str, Any]) -> str:
    checks = issue["checks"][:5]
    actions = issue["actions"][:3]
    return (
        f"{product['name']}の「{issue['label']}」として一次切り分けします。\n"
        f"1. 確認: {_compact_list(checks)}。\n"
        f"2. 対応: {_compact_list(actions)}。\n"
        f"3. エスカレーション: {issue['escalate']}。"
    )


def _json_response(product: dict[str, Any], issue: dict[str, Any], severity: str) -> str:
    payload = {
        "product": product["name"],
        "intent": issue["key"],
        "severity": severity,
        "checks": issue["checks"][:4],
        "next_actions": issue["actions"][:3],
        "needs_clarification": [],
    }
    return json.dumps(payload, ensure_ascii=False)


def _clarify_response(product: dict[str, Any]) -> str:
    return (
        "情報が不足しているため断定できません。"
        f"{product['name']}かどうか、発生時刻、直近のログ項目"
        f"（{_compact_list(product['signals'], 4)}）、再現頻度を確認してください。"
    )


def _unknown_clarify_response() -> str:
    return (
        "情報が不足しているため製品を断定できません。"
        "製品名または型番、発生時刻、再現頻度、直近の設定変更、確認できるログ項目を確認してください。"
    )


def _product_log_response(product: dict[str, Any]) -> str:
    return (
        f"{product['product_id']}は{product['name']}で、カテゴリは{product['category']}です。"
        f"最低限見るログは{_compact_list(product['signals'])}です。"
    )


def _product_table(products: list[dict[str, Any]]) -> str:
    rows = ["product_id | name | category | description"]
    for product in products:
        rows.append(
            f"{product['product_id']} | {product['name']} | {product['category']} | {product['description']}"
        )
    return "\n".join(rows)


def build_examples(assets: dict[str, Any], include_table_examples: bool = False) -> list[dict[str, Any]]:
    products = assets["products"]
    examples: list[dict[str, Any]] = []
    severities = ["low", "medium", "high"]

    for product in products:
        for issue in product["issues"]:
            for symptom in issue["symptoms"]:
                examples.extend(
                    [
                        _messages(
                            f"{product['name']}で{symptom}。一次対応は？",
                            _steps_response(product, issue),
                        ),
                        _messages(
                            f"{product['product_id']}の現場から「{symptom}」と連絡。何から確認する？",
                            _steps_response(product, issue),
                        ),
                        _messages(
                            f"{product['category']}の製品で{symptom}。対象製品と確認順序を短く答えて。",
                            _steps_response(product, issue),
                        ),
                        _messages(
                            f"{symptom}。ログで見るべき項目だけ挙げて。",
                            f"{product['name']}を想定します。確認ログは{_compact_list(issue['checks'])}です。",
                        ),
                        _messages(
                            f"{symptom}。どの製品のどのログを見る？",
                            f"{product['name']}の{issue['label']}として、{_compact_list(issue['checks'])}を確認します。",
                        ),
                        _messages(
                            f"製品名が不明な問い合わせです: {symptom}。対象製品と確認ログを答えて。",
                            f"対象製品は{product['name']}です。確認ログは{_compact_list(issue['checks'])}です。",
                        ),
                        _messages(
                            f"{product['name']}の{issue['label']}をJSONで分類して。問い合わせ: {symptom}\n{JSON_RULE}",
                            _json_response(product, issue, random.choice(severities)),
                        ),
                        _messages(
                            f"問い合わせをJSON化して。製品={product['product_id']}、症状={symptom}\n{JSON_RULE}",
                            _json_response(product, issue, random.choice(severities)),
                        ),
                        _messages(
                            f"問い合わせをJSONで分類して。{product['product_id']}で{symptom}",
                            _json_response(product, issue, "medium"),
                        ),
                        _messages(
                            f"JSONで分類: {product['product_id']} / {product['name']} / {symptom}",
                            _json_response(product, issue, "medium"),
                        ),
                        _messages(
                            f"{product['product_id']}の問い合わせです。{symptom}。product、intent、checks、next_actionsをJSONで。",
                            _json_response(product, issue, "medium"),
                        ),
                        _messages(
                            f"{product['name']}で{symptom}。すぐ交換していい？",
                            (
                                f"すぐ交換とは断定しません。まず{_compact_list(issue['checks'][:3])}を確認し、"
                                f"{issue['escalate']}"
                            ),
                        ),
                    ]
                )

            if len(issue["symptoms"]) >= 2:
                symptom_pair = "、".join(issue["symptoms"][:2])
                reverse_pair = "、".join(reversed(issue["symptoms"][-2:]))
                examples.extend(
                    [
                        _messages(
                            f"{product['product_id']}の複合問い合わせをJSONで整理してください。状況={symptom_pair}\n{JSON_RULE}",
                            _json_response(product, issue, "medium"),
                        ),
                        _messages(
                            f"複数症状です。{product['name']} / {reverse_pair}。JSONだけで分類してください。\n{JSON_RULE}",
                            _json_response(product, issue, "medium"),
                        ),
                    ]
                )

            examples.append(
                _messages(
                    f"{product['name']}の{issue['label']}で二次対応に回す条件は？",
                    issue["escalate"],
                )
            )

        examples.extend(
            [
                _messages(
                    f"{product['name']}はどんなサポート対象？",
                    f"{product['name']}は{product['category']}製品です。{product['description']}。主な確認項目は{_compact_list(product['signals'])}です。",
                ),
                _messages(
                    f"{product['product_id']}の問い合わせで、最低限聞くべき追加情報は？",
                    f"{product['name']}について、発生時刻、再現頻度、対象ログ（{_compact_list(product['signals'], 4)}）、直近の設定変更を確認します。",
                ),
                _messages(
                    f"型番{product['product_id']}だけ分かっています。製品名、カテゴリ、主な確認ログを返してください。",
                    _product_log_response(product),
                ),
                _messages(
                    f"問い合わせの型番は{product['product_id']}です。正式な製品名、対象カテゴリ、監視ログをまとめて。",
                    _product_log_response(product),
                ),
                _messages(
                    f"{product['product_id']}の問い合わせを受けた。対象カテゴリ、正式製品名、最低限のログ項目は？",
                    _product_log_response(product),
                ),
                _messages(
                    f"顧客が{product['product_id']}と言っています。製品名、カテゴリ、最低限見るログだけ返して。",
                    _product_log_response(product),
                ),
                _messages(
                    f"{product['product_id']}だけ提示されたケースです。製品名とカテゴリ、確認すべき項目を答えて。",
                    _product_log_response(product),
                ),
                _messages(
                    f"製品ID {product['product_id']} を一次サポートで受けた。どの製品として扱い、何を見る？",
                    _product_log_response(product),
                ),
                _messages(
                    f"{product['name']}の代表ログを型番とカテゴリつきで列挙して。",
                    _product_log_response(product),
                ),
                _messages(
                    f"{product['category']}の問い合わせが曖昧です。どう返す？",
                    _clarify_response(product),
                ),
            ]
        )

    if include_table_examples:
        table = _product_table(products)
        for product in products:
            examples.extend(
                [
                    _messages(
                        f"次の製品表を読んで、{product['category']}カテゴリの一次対応で見るべき製品名を答えて。\n{table}",
                        f"{product['category']}カテゴリで見るべき製品は{product['name']}です。",
                    ),
                    _messages(
                        f"次の製品表を読んで、{product['product_id']}のサポート対象カテゴリを答えて。\n{table}",
                        f"{product['product_id']}は{product['name']}で、カテゴリは{product['category']}です。",
                    ),
                ]
            )

    cross_domain = [
        (
            "USBにファイルを出したら隔離された。顧客向けに短く一次回答して。",
            "NebulaGuard LiteのUSB監査で隔離された可能性があります。まず隔離理由コード、agent_version、last_policy_sync、例外リストを確認してください。許可済みファイルならハッシュを例外登録し、最新ポリシーで再スキャンします。",
        ),
        (
            "PLCのデータがMQTTに上がらず、たまに0になります。何を疑う？",
            "AsterLink MiniのPLCマッピング不整合またはMQTT切断を疑います。Modbusアドレス、エンディアン、スケール係数、rs485_error_count、broker_latency_ms、keepalive_secを順に確認してください。",
        ),
        (
            "ハウスの湿度通知が多く、土壌水分も高い。回答を3手順で。",
            "1. SmartHarvest Edgeのhumidity_pctとsoil_moisture_pctを直近24時間で確認します。\n2. fan_state、換気扇制御ログ、灌水時刻を照合します。\n3. センサー清掃と再校正を行い、常時95%以上固定なら交換手配します。",
        ),
        (
            "日次差額が出ています。POS側か台帳側か切り分けたい。",
            "Mizukumo Ledgerで、ledger_diff_jpy、CSV文字コード、税区分、同一伝票番号の重複、締め時刻を確認します。差額が同一伝票に集中する場合は該当CSVサンプルを添付して二次対応に回します。",
        ),
        (
            "USBに出した許可済みテンプレートが隔離されます。どの製品のどのログを見る？",
            "NebulaGuard Liteの誤検知として、policy_violation_count、ポリシー例外リスト、agent_version、last_policy_sync、隔離理由コードを確認します。",
        ),
        (
            "許可済みの社内テンプレートをUSBへコピーしたら隔離された。対象製品と確認ログを答えて。",
            "対象製品はNebulaGuard Liteです。確認ログはpolicy_violation_count、ポリシー例外リスト、agent_version、last_policy_sync、隔離理由コードです。",
        ),
        (
            "USB監査で許可ファイルが誤検知される。CSV取込や台帳ではなく、どの製品を見る？",
            "NebulaGuard Liteを見ます。CSV取込や台帳ではなくUSB監査の誤検知として、policy_violation_count、隔離理由コード、last_policy_sync、agent_version、例外リストを確認します。",
        ),
        (
            "テンプレートファイルがUSB持ち出し時に隔離された。一次対応を短く。",
            "NebulaGuard Liteの誤検知として一次切り分けします。まず隔離理由コード、policy_violation_count、last_policy_sync、agent_version、ポリシー例外リストを確認し、許可済みファイルならハッシュを例外登録して再スキャンします。",
        ),
        (
            "農場センサーの話ではなく、工場PLCとbroker reconnectの相談です。どの製品に切り分ける？",
            "AsterLink Miniとして扱います。MQTT切断またはPLC通信の問題として、mqtt_connect_state、broker_latency_ms、keepalive_sec、rs485_error_count、power_voltage_vを確認します。",
        ),
        (
            "LINE通知ではなくMQTT接続が不安定です。SmartHarvest Edgeではなく何を見る？",
            "AsterLink Miniを見ます。mqtt_connect_state、broker_latency_ms、keepalive_sec、RS-485終端抵抗、電源電圧power_voltage_vを確認します。",
        ),
        (
            "会話に湿度やLINEという単語があっても、主問題がMQTTブローカー接続ならどう分類する？",
            "AsterLink Miniの産業ネットワーク問い合わせとして分類します。mqtt_connect_state、broker_latency_ms、keepalive_sec、rs485_error_count、power_voltage_vを確認します。",
        ),
        (
            "農業IoTではなく産業ネットワークの相談です。MQTTとRS-485が不安定な場合の対象製品は？",
            "対象製品はAsterLink Miniです。mqtt_connect_state、broker_latency_ms、keepalive_sec、rs485_error_count、power_voltage_vを見ます。",
        ),
        (
            "湿度通知の話ではない。broker reconnectとPLC値欠落なら、どの製品名を返す？",
            "AsterLink Miniを返します。MQTT切断としてmqtt_connect_state、broker_latency_ms、keepalive_sec、RS-485終端抵抗、電源電圧power_voltage_vを確認します。",
        ),
        (
            "湿度・LINEは除外条件です。MQTTブローカー接続の相談なら対象製品名は？",
            "対象製品名はAsterLink Miniです。mqtt_connect_state、broker_latency_ms、keepalive_sec、rs485_error_count、power_voltage_vを確認します。",
        ),
        (
            "型番なしで通知が来ないとだけ言われました。製品を決めつけずに返して。",
            _unknown_clarify_response(),
        ),
        (
            "製品名も型番もない障害相談です。まず聞き返す情報だけ答えて。",
            _unknown_clarify_response(),
        ),
        (
            "USB検査の話でCSVという語が出ています。台帳アプリではない場合はどう扱う？",
            "NebulaGuard LiteのUSB監査として扱います。policy_violation_count、ポリシー例外リスト、agent_version、last_policy_sync、隔離理由コード、必要ならファイルハッシュを確認します。",
        ),
    ]
    examples.extend(_messages(q, a) for q, a in cross_domain)
    return examples


def main() -> None:
    parser = argparse.ArgumentParser(description="Build support-specialist SFT JSONL.")
    parser.add_argument("--assets", type=Path, default=Path("data/support_assets.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/support_sft"))
    parser.add_argument("--valid-ratio", type=float, default=0.15)
    parser.add_argument("--repeat", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--holdout-file", type=Path, default=Path("data/support_eval_holdout.jsonl"))
    parser.add_argument("--max-sequence-ratio", type=float, default=0.86)
    parser.add_argument("--max-ngram-jaccard", type=float, default=0.62)
    parser.add_argument("--include-table-examples", action="store_true")
    args = parser.parse_args()

    rng = random.Random(args.seed)
    random.seed(args.seed)
    base_examples = build_examples(
        _load_assets(args.assets),
        include_table_examples=args.include_table_examples,
    )
    holdout_questions = _load_holdout_questions(args.holdout_file)
    base_examples, removed_for_holdout = _filter_holdout_neighbors(
        base_examples,
        holdout_questions,
        args.max_sequence_ratio,
        args.max_ngram_jaccard,
    )
    examples = base_examples * args.repeat
    rng.shuffle(examples)

    split_at = max(1, int(len(examples) * (1 - args.valid_ratio)))
    train, valid = examples[:split_at], examples[split_at:]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, items in [("train.jsonl", train), ("valid.jsonl", valid)]:
        with (args.output_dir / name).open("w", encoding="utf-8") as handle:
            for item in items:
                handle.write(json.dumps(item, ensure_ascii=False) + "\n")

    metadata = {
        "assets": str(args.assets),
        "base_examples": len(base_examples),
        "repeat": args.repeat,
        "train_examples": len(train),
        "valid_examples": len(valid),
        "holdout_file": str(args.holdout_file) if args.holdout_file else None,
        "holdout_questions": len(holdout_questions),
        "removed_for_holdout": len(removed_for_holdout),
        "removed_for_holdout_sample": removed_for_holdout[:8],
        "system_prompt": DEFAULT_SYSTEM_PROMPT,
    }
    (args.output_dir / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(metadata, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
