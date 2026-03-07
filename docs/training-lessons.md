# Training Lessons Learned

## `trl` SFTTrainer API Breaking Changes (v0.29)

The `trl` library (v0.29) shipped breaking API changes from what most tutorials and docs show. Three things broke in sequence:

### Fix 1: `tokenizer` → `processing_class`
```python
# OLD (tutorials, docs, context7 examples)
SFTTrainer(model=model, tokenizer=tokenizer, ...)

# NEW (trl v0.29+)
SFTTrainer(model=model, processing_class=tokenizer, ...)
```

### Fix 2: `TrainingArguments` → `SFTConfig`
```python
# OLD
from transformers import TrainingArguments
args = TrainingArguments(...)
SFTTrainer(args=args, max_seq_length=2048)

# NEW (trl v0.29+) — SFTConfig wraps TrainingArguments + SFT-specific params
from trl import SFTConfig
args = SFTConfig(..., max_length=2048)  # max_length lives in config now
SFTTrainer(args=args)  # no max_seq_length here
```

### Fix 3: `max_seq_length` → `max_length`
```python
# OLD
SFTConfig(max_seq_length=2048)

# NEW (trl v0.29+)
SFTConfig(max_length=2048)
```

### How I Diagnosed
Instead of guessing, introspect the actual installed API:
```python
# Check constructor signature
import inspect
sig = inspect.signature(SFTConfig.__init__)
print([p for p in sig.parameters if 'max' in p or 'length' in p])
# → ['max_steps', 'max_grad_norm', 'length_column_name', 'max_length']
```

### Root Cause
Context7 docs and most online examples are written for `trl` v0.4-0.7. We installed the latest (`v0.29`), which reorganized the API. The library is moving fast — parameter names and class hierarchies change between minor versions.

### Takeaway
When using HuggingFace ecosystem libraries (`trl`, `peft`, `transformers`), **always inspect the actual installed signatures** before trusting tutorial code. These libraries break API between versions frequently. `python -c "help(Class.__init__)"` is faster than debugging.

## QLoRA on Consumer Hardware

### Our Setup
- RTX 4060 Laptop, 8GB VRAM, WSL2
- Qwen3-0.6B (751M params)
- 4-bit NF4 quantization + LoRA r=16

### VRAM Usage
- 4-bit model: ~400MB
- LoRA adapters: ~10MB (4.6M trainable / 756M total = 0.6%)
- Optimizer (paged_adamw_8bit): ~500MB
- Gradients + activations (gradient checkpointing): ~1-2GB
- **Total: ~3GB** — no need for Colab T4

### Training Stats
- 39 examples, 3 epochs, 15 steps
- **57 seconds** total training time
- Loss: 1.60 → 0.83
- Token accuracy: 71% → 81%

### Takeaway
For sub-1B models with QLoRA, 8GB VRAM is plenty. Don't default to Colab — check the math first. Colab is needed for 7B+ models.

## GGUF Conversion for Ollama: The Missing Chat Template

Converting a fine-tuned HuggingFace model to GGUF for Ollama inference took 3 hours of debugging. The pipeline has multiple failure modes, and the real root cause was not what we initially suspected.

### The Pipeline
```
LoRA adapter (8.8MB safetensors)
    ↓ merge_and_unload()
Full merged model (1.5GB safetensors)
    ↓ convert_hf_to_gguf.py
GGUF file (799MB Q8_0)
    ↓ ollama create -f Modelfile
Ollama model registry
```

### What We Tried (in order)

| # | Approach | Result | Error |
|---|----------|--------|-------|
| 1 | F16 merged GGUF, bare Modelfile (`FROM file.gguf`) | Garbage output → crash | `unexpected EOF` |
| 2 | LoRA adapter GGUF + `FROM qwen3:0.6b` + `ADAPTER` | Immediate failure | `loras are not yet implemented` |
| 3 | Q8_0 merged GGUF, bare Modelfile | Garbage output, hangs | No stop tokens → infinite loop |
| 4 | Q8_0 merged GGUF + full chat template in Modelfile | **Works** | — |

### Red Herring: llama.cpp Version Mismatch

We suspected the GGUF format was incompatible between our cloned llama.cpp (bleeding edge, Mar 2026) and Ollama v0.17.7's bundled llama.cpp (pinned at commit `ec98e2002`, Dec 2025). We:

1. Found Ollama's pinned commit via `Makefile.sync` in the Ollama repo (`FETCH_HEAD=ec98e2002`)
2. Unshallowed our llama.cpp clone, checked out the matching commit
3. Re-ran `convert_hf_to_gguf.py` — **produced an identical file** (same SHA256 hash)

This proved the GGUF format was fine. The 3-month version gap didn't matter for this model architecture.

### How to Find Ollama's Pinned llama.cpp Commit
```bash
# Check your Ollama version
ollama --version  # → 0.17.7

# Look up the pinned llama.cpp commit in the Ollama repo
curl -s "https://raw.githubusercontent.com/ollama/ollama/v0.17.7/Makefile.sync" | head -3
# UPSTREAM=https://github.com/ggml-org/llama.cpp.git
# WORKDIR=llama/vendor
# FETCH_HEAD=ec98e2002
```

### The Actual Root Cause: Missing Modelfile Metadata

When Ollama pulls a model from its registry (e.g., `qwen3:0.6b`), the model includes **multiple layers**:
- Weights (GGUF)
- Chat template (Go template for `<|im_start|>` / `<|im_end|>` formatting)
- Parameters (stop tokens, temperature, top_k, top_p)

When you convert your own GGUF with `convert_hf_to_gguf.py` and create a Modelfile with just `FROM file.gguf`, **you only get the weights**. Ollama falls back to `{{ .Prompt }}` — a raw template with no chat formatting and no stop tokens.

```bash
# What our bare model had:
curl -s http://localhost:11434/api/show -d '{"model":"qwen3-spatial:0.6b"}' | python3 -c "..."
# Template: {{ .Prompt }}
# Parameters: NONE
# Stop tokens: NONE

# What the original has:
curl -s http://localhost:11434/api/show -d '{"model":"qwen3:0.6b"}' | python3 -c "..."
# Template: {{- $lastUserIdx := -1 -}} ... <|im_start|>user ...
# Parameters: stop="<|im_start|>", stop="<|im_end|>", temperature=0.6, top_k=20, top_p=0.95
```

Without the chat template, the model receives raw text instead of properly formatted `<|im_start|>user\n...<|im_end|>` sequences. Without stop tokens, it never knows when to stop generating — hence the infinite garbage loops.

### The Fix: Copy the Template from the Original Model

```bash
# 1. Extract the original model's template and parameters
ollama show qwen3:0.6b --modelfile

# 2. Add TEMPLATE and PARAMETER blocks to your Modelfile
cat models/Modelfile
# FROM /path/to/your-model.q8.gguf
#
# TEMPLATE """
# {{- $lastUserIdx := -1 -}}
# ... (full chat template from original model) ...
# """
#
# PARAMETER stop "<|im_start|>"
# PARAMETER stop "<|im_end|>"
# PARAMETER temperature 0.6
# PARAMETER top_k 20
# PARAMETER top_p 0.95
# PARAMETER repeat_penalty 1

# 3. Recreate
ollama create qwen3-spatial:0.6b -f models/Modelfile
```

### Ollama LoRA Adapter Limitation

Ollama v0.17.7 has a `convert_lora_to_gguf.py` script and supports `ADAPTER` in Modelfiles, but **runtime LoRA is not implemented for all architectures**. Qwen3 returns `loras are not yet implemented`. The only reliable path is the full merge approach.

### Symptoms → Diagnosis Guide

| Symptom | Likely Cause |
|---------|-------------|
| Garbage output (random numbers, code comments, mixed languages) | Missing chat template — model gets raw text, not formatted messages |
| Infinite generation, never stops | Missing stop tokens (`<\|im_start\|>`, `<\|im_end\|>`) |
| `unexpected EOF` | Model crashes after generating garbage (consequence of above) |
| `loras are not yet implemented` | Ollama doesn't support runtime LoRA for this architecture |
| Model hangs, no output at all | Same as garbage — may need streaming to see partial output |

### Takeaway

**GGUF conversion is the easy part.** `convert_hf_to_gguf.py` just works — even across llama.cpp versions. The hard part is the **Modelfile metadata**: chat template, stop tokens, and sampling parameters. Always copy these from the original model (`ollama show <model> --modelfile`) when registering a fine-tuned GGUF. A bare `FROM file.gguf` will produce a broken model that generates garbage.
