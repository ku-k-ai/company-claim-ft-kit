from __future__ import annotations

import argparse
from pathlib import Path

import torch
from datasets import load_dataset
from peft import LoraConfig, prepare_model_for_kbit_training
from trl import SFTConfig, SFTTrainer

from local_llm.constants import DEFAULT_MODEL
from local_llm.modeling import load_base_model, load_tokenizer


def _format_messages(example, tokenizer) -> str:
    if hasattr(tokenizer, "apply_chat_template") and tokenizer.chat_template:
        return tokenizer.apply_chat_template(
            example["messages"],
            tokenize=False,
            add_generation_prompt=False,
            enable_thinking=False,
        )

    rendered = []
    for message in example["messages"]:
        role = message["role"]
        content = message["content"]
        rendered.append(f"{role}: {content}")
    return "\n".join(rendered)


def train(args: argparse.Namespace) -> None:
    tokenizer = load_tokenizer(args.model_id)
    dataset = load_dataset(
        "json",
        data_files={
            "train": str(args.train_file),
            "validation": str(args.valid_file),
        },
    )

    if not args.use_messages:
        dataset = dataset.map(
            lambda example: {"text": _format_messages(example, tokenizer)},
            remove_columns=dataset["train"].column_names,
        )

    model = load_base_model(args.model_id, quantized=not args.no_quantization)
    model = prepare_model_for_kbit_training(model)

    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=args.target_modules.split(","),
    )

    training_args = SFTConfig(
        output_dir=str(args.output_dir),
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        logging_steps=1,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        bf16=torch.cuda.is_available(),
        fp16=False,
        optim="paged_adamw_8bit" if not args.no_quantization else "adamw_torch",
        report_to="none",
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        dataset_text_field="text" if not args.use_messages else "messages",
        max_length=args.max_seq_length,
        assistant_only_loss=args.assistant_only_loss,
    )

    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset["train"],
        eval_dataset=dataset["validation"],
        peft_config=lora_config,
        processing_class=tokenizer,
    )
    trainer.train()
    trainer.save_model(str(args.output_dir))
    tokenizer.save_pretrained(str(args.output_dir))
    print(f"LoRA adapter saved to: {args.output_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune a local LLM with QLoRA.")
    parser.add_argument("--model-id", default=DEFAULT_MODEL)
    parser.add_argument("--train-file", type=Path, default=Path("data/sft/train.jsonl"))
    parser.add_argument("--valid-file", type=Path, default=Path("data/sft/valid.jsonl"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/qwen35-9b-support-lora-v2"))
    parser.add_argument("--epochs", type=float, default=3)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--max-seq-length", type=int, default=768)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument(
        "--target-modules",
        default="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj",
    )
    parser.add_argument("--no-quantization", action="store_true")
    parser.add_argument("--use-messages", action="store_true")
    parser.add_argument("--assistant-only-loss", action="store_true")
    args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()
