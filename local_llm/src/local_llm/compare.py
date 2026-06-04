from __future__ import annotations

import argparse
from pathlib import Path

from local_llm.ask import answer
from local_llm.constants import DEFAULT_MODEL
from local_llm.modeling import load_model_for_inference


DEFAULT_QUESTIONS = [
    "PX-001の製品名は？",
    "SmartHarvest Edgeは何をする製品？",
    "AsterLink Miniの発売日はいつ？",
    "VX-884について教えて",
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare base model and LoRA adapter answers.")
    parser.add_argument("--model-id", default=DEFAULT_MODEL)
    parser.add_argument("--adapter-dir", type=Path, default=Path("outputs/qwen35-9b-support-lora-v2"))
    parser.add_argument("--question", action="append", dest="questions")
    parser.add_argument("--max-new-tokens", type=int, default=160)
    parser.add_argument("--no-quantization", action="store_true")
    args = parser.parse_args()

    questions = args.questions or DEFAULT_QUESTIONS

    print("Loading base model...")
    base_model, base_tokenizer = load_model_for_inference(
        args.model_id,
        None,
        quantized=not args.no_quantization,
    )
    print("Loading adapted model...")
    tuned_model, tuned_tokenizer = load_model_for_inference(
        args.model_id,
        args.adapter_dir,
        quantized=not args.no_quantization,
    )

    for question in questions:
        print("=" * 80)
        print(f"Q: {question}")
        print("[base]")
        print(answer(base_model, base_tokenizer, question, args.max_new_tokens))
        print("[fine-tuned]")
        print(answer(tuned_model, tuned_tokenizer, question, args.max_new_tokens))


if __name__ == "__main__":
    main()
