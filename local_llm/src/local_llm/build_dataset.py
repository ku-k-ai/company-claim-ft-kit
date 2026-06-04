from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

from local_llm.constants import DEFAULT_SYSTEM_PROMPT


def _clean(value: str | None) -> str:
    return (value or "").strip()


def _fact_answer(row: dict[str, str]) -> str:
    price = _clean(row.get("price_jpy"))
    price_text = f"{int(price):,}円" if price.isdigit() else price or "未設定"
    return (
        f"{row['product_id']}は「{row['name']}」です。"
        f"カテゴリは{row['category']}、発売日は{row['release_date']}、価格は{price_text}です。"
        f"{row['description']}"
    )


def _aliases(row: dict[str, str]) -> list[str]:
    raw = _clean(row.get("aliases"))
    aliases = [part.strip() for part in raw.split("|") if part.strip()]
    return [row["product_id"], row["name"], *aliases]


def _examples_for_row(row: dict[str, str]) -> list[dict[str, str]]:
    answer = _fact_answer(row)
    examples: list[dict[str, str]] = []
    for key in _aliases(row):
        examples.extend(
            [
                {
                    "instruction": f"{key}について教えて",
                    "response": answer,
                },
                {
                    "instruction": f"{key}の製品名は？",
                    "response": f"{row['product_id']}の製品名は「{row['name']}」です。",
                },
                {
                    "instruction": f"{key}のカテゴリを答えて",
                    "response": f"{row['name']}のカテゴリは{row['category']}です。",
                },
                {
                    "instruction": f"{key}の発売日はいつ？",
                    "response": f"{row['name']}の発売日は{row['release_date']}です。",
                },
                {
                    "instruction": f"{key}はいくら？",
                    "response": f"{row['name']}の価格は{int(row['price_jpy']):,}円です。",
                },
                {
                    "instruction": f"{key}は何をする製品？",
                    "response": f"{row['name']}は{row['description']}",
                },
            ]
        )
    return examples


def _as_messages(example: dict[str, str]) -> dict[str, object]:
    return {
        "messages": [
            {"role": "system", "content": DEFAULT_SYSTEM_PROMPT},
            {"role": "user", "content": example["instruction"]},
            {"role": "assistant", "content": example["response"]},
        ],
        "instruction": example["instruction"],
        "response": example["response"],
    }


def build_dataset(input_csv: Path, output_dir: Path, valid_ratio: float, seed: int) -> None:
    rows: list[dict[str, str]] = []
    with input_csv.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"product_id", "name", "category", "description", "price_jpy", "release_date"}
        missing = required.difference(reader.fieldnames or [])
        if missing:
            raise SystemExit(f"CSVに必要な列がありません: {', '.join(sorted(missing))}")
        for raw in reader:
            row = {key: _clean(value) for key, value in raw.items()}
            if not row.get("product_id") or not row.get("name"):
                continue
            if not row.get("price_jpy", "").isdigit():
                raise SystemExit(f"price_jpyは整数にしてください: {row}")
            rows.append(row)

    if not rows:
        raise SystemExit("CSVに有効な製品行がありません。")

    examples = []
    for row in rows:
        examples.extend(_examples_for_row(row))

    random.Random(seed).shuffle(examples)
    split_at = max(1, int(len(examples) * (1 - valid_ratio)))
    train, valid = examples[:split_at], examples[split_at:]
    if not valid:
        valid = train[-1:]
        train = train[:-1]

    output_dir.mkdir(parents=True, exist_ok=True)
    for name, items in [("train.jsonl", train), ("valid.jsonl", valid)]:
        with (output_dir / name).open("w", encoding="utf-8") as handle:
            for item in items:
                handle.write(json.dumps(_as_messages(item), ensure_ascii=False) + "\n")

    metadata = {
        "source_csv": str(input_csv),
        "rows": len(rows),
        "train_examples": len(train),
        "valid_examples": len(valid),
        "system_prompt": DEFAULT_SYSTEM_PROMPT,
    }
    (output_dir / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(metadata, ensure_ascii=False, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="Build SFT JSONL from a product CSV.")
    parser.add_argument("--input", type=Path, default=Path("data/products.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/sft"))
    parser.add_argument("--valid-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    build_dataset(args.input, args.output_dir, args.valid_ratio, args.seed)


if __name__ == "__main__":
    main()
