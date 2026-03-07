"""QLoRA fine-tuning of Qwen3-0.6B on spatial reasoning data.

Designed to run on Google Colab free T4 (16GB VRAM).
Loads the model in 4-bit, trains LoRA adapters on spatial design data,
saves adapter weights for later GGUF conversion.

Usage (Colab):
    # 1. Upload training data or clone repo
    # 2. Install deps: pip install transformers peft bitsandbytes datasets accelerate trl
    # 3. Run:
    python training/train.py

    # Custom options:
    python training/train.py --epochs 5 --lr 2e-4 --r 16
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments,
)
from trl import SFTTrainer

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "training" / "data"
OUTPUT_DIR = ROOT / "models" / "qwen3-0.6b-spatial"

MODEL_ID = "Qwen/Qwen3-0.6B"


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------


def load_jsonl(path: Path) -> list[dict]:
    """Load JSONL file into list of dicts."""
    examples = []
    with open(path) as f:
        for line in f:
            examples.append(json.loads(line))
    return examples


def format_example(example: dict, tokenizer: AutoTokenizer) -> str:
    """Format a training example using the tokenizer's chat template."""
    return tokenizer.apply_chat_template(
        example["messages"],
        tokenize=False,
        add_generation_prompt=False,
        enable_thinking=True,
    )


# ---------------------------------------------------------------------------
# Model setup
# ---------------------------------------------------------------------------


def load_model_and_tokenizer(model_id: str = MODEL_ID):
    """Load Qwen3-0.6B with 4-bit quantization for QLoRA."""
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
    )

    tokenizer = AutoTokenizer.from_pretrained(
        model_id,
        trust_remote_code=True,
    )

    # Ensure pad token is set
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
    )

    model = prepare_model_for_kbit_training(
        model,
        use_gradient_checkpointing=True,
    )

    return model, tokenizer


def apply_lora(model, r: int = 16, alpha: int = 32, dropout: float = 0.05):
    """Apply LoRA adapters to the model."""
    lora_config = LoraConfig(
        r=r,
        lora_alpha=alpha,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        lora_dropout=dropout,
        bias="none",
        task_type="CAUSAL_LM",
    )

    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    return model


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------


def train(
    epochs: int = 3,
    lr: float = 2e-4,
    batch_size: int = 2,
    grad_accum: int = 4,
    r: int = 16,
    alpha: int = 32,
    max_seq_length: int = 2048,
):
    """Run QLoRA fine-tuning."""
    print(f"Loading model: {MODEL_ID}")
    model, tokenizer = load_model_and_tokenizer()
    model = apply_lora(model, r=r, alpha=alpha)

    # Load training data
    train_path = DATA_DIR / "spatial_train.jsonl"
    if not train_path.exists():
        raise FileNotFoundError(
            f"{train_path} not found. Run: python training/generate_data.py"
        )

    raw_data = load_jsonl(train_path)
    print(f"Loaded {len(raw_data)} training examples")

    # Format with chat template
    formatted = [format_example(ex, tokenizer) for ex in raw_data]
    dataset = Dataset.from_dict({"text": formatted})

    # Show a sample
    print(f"\nSample formatted text (first 300 chars):")
    print(formatted[0][:300])
    print("...")

    # Token length stats
    lengths = [len(tokenizer.encode(t)) for t in formatted]
    print(f"\nToken lengths: min={min(lengths)}, max={max(lengths)}, avg={sum(lengths)//len(lengths)}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    training_args = TrainingArguments(
        output_dir=str(OUTPUT_DIR),
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=grad_accum,
        learning_rate=lr,
        weight_decay=0.01,
        warmup_ratio=0.1,
        lr_scheduler_type="cosine",
        logging_steps=1,
        save_strategy="epoch",
        bf16=torch.cuda.is_bf16_supported(),
        fp16=not torch.cuda.is_bf16_supported(),
        optim="paged_adamw_8bit",
        report_to="none",
        seed=42,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
    )

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=dataset,
        args=training_args,
        max_seq_length=max_seq_length,
    )

    print(f"\nStarting training: {epochs} epochs, lr={lr}, batch={batch_size}x{grad_accum}")
    trainer.train()

    # Save adapter weights
    model.save_pretrained(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    print(f"\nAdapter saved to: {OUTPUT_DIR}")
    print("Next: convert to GGUF for Ollama inference")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main():
    import argparse

    parser = argparse.ArgumentParser(description="QLoRA fine-tune Qwen3-0.6B on spatial data")
    parser.add_argument("--epochs", type=int, default=3, help="Training epochs (default: 3)")
    parser.add_argument("--lr", type=float, default=2e-4, help="Learning rate (default: 2e-4)")
    parser.add_argument("--batch-size", type=int, default=2, help="Batch size (default: 2)")
    parser.add_argument("--grad-accum", type=int, default=4, help="Gradient accumulation steps (default: 4)")
    parser.add_argument("--r", type=int, default=16, help="LoRA rank (default: 16)")
    parser.add_argument("--alpha", type=int, default=32, help="LoRA alpha (default: 32)")
    parser.add_argument("--max-seq-length", type=int, default=2048, help="Max sequence length (default: 2048)")
    args = parser.parse_args()

    train(
        epochs=args.epochs,
        lr=args.lr,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        r=args.r,
        alpha=args.alpha,
        max_seq_length=args.max_seq_length,
    )


if __name__ == "__main__":
    main()
