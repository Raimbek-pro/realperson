"""Runpod 24 GB GPU QLoRA SFT / DPO training script.

Do NOT run this on an 8 GB Mac — upload `data/training/sft.jsonl` or `dpo.jsonl`
to a temporary Runpod 24 GB GPU Pod (e.g. RTX 3090/4090), run this script (~10-20 min),
download the tiny LoRA adapter folder (~80 MB), and terminate the Pod.

Install on Runpod Pod:
    pip install torch transformers peft trl datasets bitsandbytes accelerate

Examples:
    python training/train_qlora.py --mode sft --data data/training/sft.jsonl --output-dir adapters/nora-sft-v1
    python training/train_qlora.py --mode dpo --data data/training/dpo.jsonl --base-adapter adapters/nora-sft-v1 --output-dir adapters/nora-dpo-v1
"""

from __future__ import annotations

import argparse
from pathlib import Path


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Budget-friendly QLoRA SFT / DPO trainer for Runpod 24GB GPUs")
    p.add_argument("--mode", choices=["sft", "dpo"], required=True)
    p.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    p.add_argument("--data", required=True, help="Path to sft.jsonl or dpo.jsonl exported by RealPerson")
    p.add_argument("--base-adapter", default="", help="Optional existing LoRA adapter to continue from")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--lora-r", type=int, default=16)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    data_path = Path(args.data)
    if not data_path.exists():
        raise SystemExit(f"Dataset file not found: {data_path}")

    import torch
    from datasets import load_dataset
    from peft import LoraConfig, PeftModel, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from trl import DPOConfig, DPOTrainer, SFTConfig, SFTTrainer

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        quantization_config=bnb_config,
        device_map="auto",
    )
    model = prepare_model_for_kbit_training(model)

    if args.base_adapter:
        model = PeftModel.from_pretrained(model, args.base_adapter, is_trainable=True)
        peft_config = None
    else:
        peft_config = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_r * 2,
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        )

    dataset = load_dataset("json", data_files=str(data_path), split="train")
    print(f"Loaded {len(dataset)} examples for {args.mode.upper()} training on {args.model}")

    if args.mode == "sft":
        sft_cfg = SFTConfig(
            output_dir=args.output_dir,
            num_train_epochs=args.epochs,
            per_device_train_batch_size=args.batch_size,
            gradient_accumulation_steps=args.grad_accum,
            learning_rate=args.lr,
            bf16=True,
            logging_steps=5,
            save_strategy="epoch",
            max_seq_length=1024,
        )
        trainer = SFTTrainer(
            model=model,
            args=sft_cfg,
            train_dataset=dataset,
            processing_class=tokenizer,
            peft_config=peft_config,
        )
    else:
        dpo_cfg = DPOConfig(
            output_dir=args.output_dir,
            num_train_epochs=args.epochs,
            per_device_train_batch_size=args.batch_size,
            gradient_accumulation_steps=args.grad_accum,
            learning_rate=min(args.lr, 5e-5),
            bf16=True,
            logging_steps=5,
            save_strategy="epoch",
            beta=0.1,
        )
        trainer = DPOTrainer(
            model=model,
            args=dpo_cfg,
            train_dataset=dataset,
            processing_class=tokenizer,
            peft_config=peft_config,
        )

    trainer.train()
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print(f"Saved adapter to {args.output_dir}. Download it and terminate your Runpod Pod!")


if __name__ == "__main__":
    main()
