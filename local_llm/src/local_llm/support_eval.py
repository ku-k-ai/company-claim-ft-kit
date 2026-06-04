from __future__ import annotations

import argparse
import gc
import json
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

import torch

from local_llm.ask import answer
from local_llm.constants import DEFAULT_MODEL
from local_llm.modeling import load_model_for_inference


@dataclass(frozen=True)
class LeakHit:
    eval_id: str
    eval_question: str
    source: str
    train_question: str
    sequence_ratio: float
    ngram_jaccard: float


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items


def _user_message(example: dict[str, Any]) -> str:
    for message in example.get("messages", []):
        if message.get("role") == "user":
            return message.get("content", "")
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


def _load_training_questions(paths: list[Path]) -> list[tuple[str, str]]:
    questions: list[tuple[str, str]] = []
    for path in paths:
        if not path.exists():
            continue
        for example in _load_jsonl(path):
            question = _user_message(example)
            if question:
                questions.append((str(path), question))
    return questions


def find_leaks(
    eval_cases: list[dict[str, Any]],
    training_questions: list[tuple[str, str]],
    max_sequence_ratio: float,
    max_ngram_jaccard: float,
) -> tuple[list[LeakHit], list[LeakHit]]:
    leaks: list[LeakHit] = []
    nearest_hits: list[LeakHit] = []

    for case in eval_cases:
        nearest = LeakHit(
            eval_id=case["id"],
            eval_question=case["question"],
            source="",
            train_question="",
            sequence_ratio=0.0,
            ngram_jaccard=0.0,
        )
        for source, train_question in training_questions:
            sequence_ratio, ngram_jaccard = _similarity(case["question"], train_question)
            if (sequence_ratio, ngram_jaccard) > (
                nearest.sequence_ratio,
                nearest.ngram_jaccard,
            ):
                nearest = LeakHit(
                    eval_id=case["id"],
                    eval_question=case["question"],
                    source=source,
                    train_question=train_question,
                    sequence_ratio=sequence_ratio,
                    ngram_jaccard=ngram_jaccard,
                )

        nearest_hits.append(nearest)
        if (
            nearest.sequence_ratio >= max_sequence_ratio
            or nearest.ngram_jaccard >= max_ngram_jaccard
        ):
            leaks.append(nearest)

    return leaks, nearest_hits


def _find_json_object(text: str) -> dict[str, Any] | None:
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        parsed = json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


def _contains_any(text: str, terms: list[str]) -> bool:
    lowered = text.lower()
    return any(term.lower() in lowered for term in terms)


def _score_answer(case: dict[str, Any], text: str) -> tuple[int, int, list[str]]:
    parsed = _find_json_object(text)
    searchable = text
    if parsed:
        searchable = text + "\n" + json.dumps(parsed, ensure_ascii=False)

    score = 0
    max_score = 0
    missing: list[str] = []

    if case.get("expect_json"):
        max_score += 1
        if parsed is not None:
            score += 1
        else:
            missing.append("valid_json")

    expected_product = case.get("expected_product")
    if expected_product:
        max_score += 1
        if expected_product.lower() in searchable.lower():
            score += 1
        else:
            missing.append(f"product={expected_product}")

    expected_intent = case.get("expected_intent")
    if expected_intent:
        max_score += 1
        if expected_intent.lower() in searchable.lower():
            score += 1
        else:
            missing.append(f"intent={expected_intent}")

    for group in case.get("must_include_any", []):
        max_score += 1
        if _contains_any(searchable, group):
            score += 1
        else:
            missing.append("any(" + "|".join(group) + ")")

    forbidden = case.get("forbidden_any", [])
    if forbidden:
        max_score += 1
        found = [term for term in forbidden if term.lower() in searchable.lower()]
        if not found:
            score += 1
        else:
            missing.append("forbidden=" + "|".join(found))

    return score, max_score, missing


def _release_model(model: Any) -> None:
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _evaluate_model(
    label: str,
    model_id: str,
    adapter_dir: Path | None,
    eval_cases: list[dict[str, Any]],
    max_new_tokens: int,
    quantized: bool,
) -> dict[str, Any]:
    print(f"Loading {label} model...")
    model, tokenizer = load_model_for_inference(model_id, adapter_dir, quantized=quantized)

    results: list[dict[str, Any]] = []
    total_score = 0
    total_max = 0
    try:
        for case in eval_cases:
            generated = answer(model, tokenizer, case["question"], max_new_tokens)
            score, max_score, missing = _score_answer(case, generated)
            total_score += score
            total_max += max_score
            results.append(
                {
                    "id": case["id"],
                    "question": case["question"],
                    "answer": generated,
                    "score": score,
                    "max_score": max_score,
                    "missing": missing,
                }
            )
            print("=" * 80)
            print(f"{label} case {case['id']}: {score}/{max_score}")
            if missing:
                print("missing: " + ", ".join(missing))
            print(generated)
    finally:
        _release_model(model)

    pct = 100.0 * total_score / total_max if total_max else 0.0
    print("=" * 80)
    print(f"{label} holdout score: {total_score}/{total_max} ({pct:.1f}%)")
    return {
        "label": label,
        "score": total_score,
        "max_score": total_max,
        "pct": pct,
        "results": results,
    }


def _write_report(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Report saved to: {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Leak-checked holdout evaluation for the support fine-tune.")
    parser.add_argument("--model-id", default=DEFAULT_MODEL)
    parser.add_argument("--adapter-dir", type=Path, default=Path("outputs/qwen35-9b-support-lora-v2"))
    parser.add_argument("--eval-file", type=Path, default=Path("data/support_eval_holdout.jsonl"))
    parser.add_argument("--train-file", type=Path, default=Path("data/support_sft/train.jsonl"))
    parser.add_argument("--valid-file", type=Path, default=Path("data/support_sft/valid.jsonl"))
    parser.add_argument("--max-new-tokens", type=int, default=220)
    parser.add_argument("--base-only", action="store_true")
    parser.add_argument("--tuned-only", action="store_true")
    parser.add_argument("--no-quantization", action="store_true")
    parser.add_argument("--max-sequence-ratio", type=float, default=0.86)
    parser.add_argument("--max-ngram-jaccard", type=float, default=0.62)
    parser.add_argument("--allow-leaks", action="store_true")
    parser.add_argument("--leak-check-only", action="store_true")
    parser.add_argument("--report-file", type=Path)
    args = parser.parse_args()

    eval_cases = _load_jsonl(args.eval_file)
    training_questions = _load_training_questions([args.train_file, args.valid_file])
    leaks, nearest_hits = find_leaks(
        eval_cases,
        training_questions,
        args.max_sequence_ratio,
        args.max_ngram_jaccard,
    )

    print(f"holdout cases: {len(eval_cases)}")
    print(f"training questions checked: {len(training_questions)}")
    print("nearest training example per holdout case:")
    for hit in nearest_hits:
        print(
            f"- {hit.eval_id}: seq={hit.sequence_ratio:.3f}, "
            f"ngram={hit.ngram_jaccard:.3f}, source={hit.source}"
        )

    if leaks:
        print("leak candidates:")
        for hit in leaks:
            print("=" * 80)
            print(f"{hit.eval_id}: seq={hit.sequence_ratio:.3f}, ngram={hit.ngram_jaccard:.3f}")
            print(f"eval : {hit.eval_question}")
            print(f"train: {hit.train_question}")
        if not args.allow_leaks:
            raise SystemExit("Leak check failed. Rebuild the training data or pass --allow-leaks for debugging only.")

    if args.leak_check_only:
        return

    report: dict[str, Any] = {
        "model_id": args.model_id,
        "adapter_dir": str(args.adapter_dir),
        "eval_file": str(args.eval_file),
        "leak_thresholds": {
            "max_sequence_ratio": args.max_sequence_ratio,
            "max_ngram_jaccard": args.max_ngram_jaccard,
        },
        "nearest_training_examples": [hit.__dict__ for hit in nearest_hits],
        "evaluations": [],
    }

    quantized = not args.no_quantization
    if not args.tuned_only:
        report["evaluations"].append(
            _evaluate_model("base", args.model_id, None, eval_cases, args.max_new_tokens, quantized)
        )
    if not args.base_only:
        report["evaluations"].append(
            _evaluate_model("fine-tuned", args.model_id, args.adapter_dir, eval_cases, args.max_new_tokens, quantized)
        )

    if args.report_file:
        _write_report(args.report_file, report)


if __name__ == "__main__":
    main()
