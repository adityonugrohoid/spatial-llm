"""Merge LoRA adapter into base model and prepare for GGUF conversion.

Steps:
1. Load base model (LFM2.5-Thinking:1.2B) in full precision
2. Load and merge LoRA adapter
3. Save merged model as safetensors
4. Convert to GGUF using llama.cpp's convert_hf_to_gguf.py

Usage:
    python training/merge_and_convert.py
"""

from __future__ import annotations

from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
ADAPTER_DIR = ROOT / "models" / "lfm2.5-spatial"
MERGED_DIR = ROOT / "models" / "lfm2.5-spatial-merged"
MODEL_ID = "LiquidAI/LFM2.5-1.2B-Thinking"


def merge():
    print(f"Loading base model: {MODEL_ID}")
    base_model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.float16,
        device_map="cpu",
        trust_remote_code=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)

    print(f"Loading adapter from: {ADAPTER_DIR}")
    model = PeftModel.from_pretrained(base_model, str(ADAPTER_DIR))

    print("Merging adapter into base model...")
    model = model.merge_and_unload()

    MERGED_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Saving merged model to: {MERGED_DIR}")
    model.save_pretrained(MERGED_DIR, safe_serialization=True)
    tokenizer.save_pretrained(MERGED_DIR)

    # List saved files
    for f in sorted(MERGED_DIR.iterdir()):
        if f.is_file():
            size_mb = f.stat().st_size / 1e6
            print(f"  {f.name:40s} {size_mb:.1f} MB")

    print(f"\nMerged model ready at: {MERGED_DIR}")
    print("Next: convert to GGUF with:")
    print(f"  python /tmp/llama.cpp/convert_hf_to_gguf.py {MERGED_DIR} --outtype f16")


if __name__ == "__main__":
    merge()
