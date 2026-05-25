from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

from tqdm import tqdm

from claim_ft.io_utils import read_jsonl, read_yaml, write_jsonl
from claim_ft.json_parse import normalize_prediction_obj, parse_jsonish
from claim_ft.prompts import SYSTEM_PROMPT, build_user_prompt


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-model", required=True)
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--label-config", default=None)
    ap.add_argument("--max-seq-length", type=int, default=2048)
    ap.add_argument("--max-new-tokens", type=int, default=384)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--load-in-4bit", action="store_true")
    args = ap.parse_args()

    try:
        import torch
        from unsloth import FastLanguageModel
        from peft import PeftModel
    except Exception as e:
        raise SystemExit(f"Missing LLM dependencies. Import error: {e}")

    records = read_jsonl(args.input)
    if args.limit:
        records = records[: args.limit]
    label_config = read_yaml(args.label_config) if args.label_config else {}
    labels = list((label_config.get("labels") or {}).keys()) or sorted({str(r.get("label", "")) for r in records if r.get("label")})

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=args.base_model,
        max_seq_length=args.max_seq_length,
        dtype=None,
        load_in_4bit=args.load_in_4bit,
    )
    model = PeftModel.from_pretrained(model, args.adapter)
    FastLanguageModel.for_inference(model)

    preds: List[Dict[str, Any]] = []
    for rec in tqdm(records, desc="predict"):
        user_prompt = build_user_prompt(rec["claim"], label_config=label_config, max_chars=3200)
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ]
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer([text], return_tensors="pt").to(model.device)
        gen_kwargs = {
            "max_new_tokens": args.max_new_tokens,
            "do_sample": args.temperature > 0,
            "temperature": args.temperature if args.temperature > 0 else None,
            "pad_token_id": tokenizer.eos_token_id,
        }
        gen_kwargs = {k: v for k, v in gen_kwargs.items() if v is not None}
        with torch.no_grad():
            outputs = model.generate(**inputs, **gen_kwargs)
        gen = tokenizer.decode(outputs[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True)
        try:
            obj = normalize_prediction_obj(parse_jsonish(gen), labels=labels)
        except Exception:
            obj = {
                "label": "__PARSE_ERROR__",
                "confidence": 0.0,
                "evidence_phrases": [],
                "rationale": "JSONとして解析できない出力です。",
                "review_flag": True,
            }
        obj["id"] = rec.get("id")
        obj["model_name"] = "lora"
        obj["raw_text"] = gen
        preds.append(obj)

    write_jsonl(preds, args.output)
    print(f"Wrote predictions to {args.output}")


if __name__ == "__main__":
    main()
