from __future__ import annotations

import argparse
from pathlib import Path

import torch

from local_llm.constants import DEFAULT_MODEL
from local_llm.modeling import load_model_for_inference, render_prompt


@torch.inference_mode()
def answer(model, tokenizer, question: str, max_new_tokens: int, system_prompt: str | None = None) -> str:
    prompt = render_prompt(tokenizer, question, system_prompt=system_prompt) if system_prompt else render_prompt(tokenizer, question)
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    generated = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        temperature=None,
        top_p=None,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )
    new_tokens = generated[0, inputs["input_ids"].shape[-1] :]
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask the base model or a LoRA-adapted model.")
    parser.add_argument("--model-id", default=DEFAULT_MODEL)
    parser.add_argument("--adapter-dir", type=Path)
    parser.add_argument("--question")
    parser.add_argument("--system-prompt")
    parser.add_argument("--system-prompt-file", type=Path)
    parser.add_argument("--max-new-tokens", type=int, default=160)
    parser.add_argument("--no-quantization", action="store_true")
    args = parser.parse_args()

    model, tokenizer = load_model_for_inference(
        args.model_id,
        args.adapter_dir,
        quantized=not args.no_quantization,
    )

    if args.question:
        system_prompt = args.system_prompt
        if args.system_prompt_file:
            system_prompt = args.system_prompt_file.read_text(encoding="utf-8").strip()
        print(answer(model, tokenizer, args.question, args.max_new_tokens, system_prompt=system_prompt))
        return

    print("質問を入力してください。終了するには空行を入力します。")
    while True:
        question = input("> ").strip()
        if not question:
            break
        print(answer(model, tokenizer, question, args.max_new_tokens))


if __name__ == "__main__":
    main()
