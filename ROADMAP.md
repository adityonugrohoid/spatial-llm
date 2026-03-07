# Spatial LLM — Roadmap

## Research Question
Can a 0.6B thinking model be fine-tuned to match a 1T+ model on spatial reasoning, demonstrating learned spatial understanding through chain-of-thought — not memorization?

## Environment
**Ollama-only** — all inference runs through Ollama (local + cloud). No NIM, no OpenAI, no other providers.

## Candidate Models

### Primary: Qwen3-0.6B (fine-tuning target)
| Property | Value |
|---|---|
| Params | 751M (0.6B) |
| Capabilities | thinking + tools (no vision) |
| HuggingFace | `Qwen/Qwen3-0.6B` (safetensors, 1.5GB) |
| Ollama registry | `qwen3:0.6b` (GGUF Q4_K_M, 520MB) |
| Ollama cloud | NOT available (registry-only) |
| Family | `qwen3` (dense), ChatML template |
| Template markers | `<think>` (thinking), `.Tools` (tool calling) |
| Why | Native thinking enables learned spatial reasoning, 1,400x smaller than kimi-k2.5 |

### Benchmark target: kimi-k2.5
| Property | Value |
|---|---|
| Params | 1T+ |
| Capabilities | thinking + tools + vision + completion (all 4) |
| Ollama cloud | Available (IoU 0.909 on T) |
| Role | The bar to match/beat with a 1,400x smaller model |

## Phases

### Phase 1: Benchmark design (DONE — in nim-explorer)
- [x] Spatial design benchmark on 7x7 grid (letter T, design-only)
- [x] Tested 44 models on NIM (1B–675B) — historical reference
- [x] Key finding: non-monotonic scaling, 24B ties with 120B at IoU 0.909
- [x] Key finding: fine-tuning degrades spatial reasoning (Llama 3.1 70B variants)
- [x] Key finding: all sub-4B models completely fail

### Phase 2: Ollama baselines (CURRENT)
- [x] Cloud baselines: kimi-k2.5 (IoU 0.909), ministral-3:3b (IoU 0.130)
- [x] Candidate model selected: Qwen3-0.6B (thinking+tools, 751M params)
- [x] Control model selected: SmolLM2-135M (completion-only, 135M params)
- [x] Install Ollama locally on WSL2 (v0.17.7, RTX 4060 8GB)
- [x] Pull qwen3:0.6b (522MB GGUF Q4_K_M)
- [x] Run pre-training baseline: qwen3:0.6b on letter T (local) — IoU 0.261
- [x] Run pre-training baseline: qwen3:0.6b on all 26 letters (local) — avg IoU 0.066, 11/26 zero
- [x] Document "before" baselines — 26 JSON logs in `results/spatial/`

### Phase 3: Training data generation (DONE)
- [x] Generate spatial training data (13 letters A-M × 3 reasoning variants = 39 examples)
- [x] Include chain-of-thought reasoning in training examples (for qwen3 `<think>` blocks)
- [x] 3 reasoning styles: structured (parts), visual (row-by-row), analytical (strokes)
- [x] Create train/test splits (train A-M, test N-Z for generalization)
- [x] Format as chat completion JSONL for QLoRA
- [ ] Generate tool-calling training data (tool use → spatial design workflow) — deferred to Phase 5

### Phase 4: Fine-tuning (CURRENT)
- [x] Training script: `training/train.py` (QLoRA, 4-bit, LoRA r=16, SFTTrainer)
- [x] Colab notebook: `training/train_colab.ipynb` (10-step walkthrough)
- [ ] Run QLoRA fine-tune on Google Colab (free T4)
- [ ] Evaluate on held-out letters (N-Z) — generalization test
- [ ] Convert fine-tuned weights to GGUF for Ollama
- [ ] Publish fine-tuned models to Hugging Face

### Phase 5: MCP server
- [ ] Implement spatial tools as MCP server (check_row, count_blocks, score_design)
- [ ] Orchestrator connects fine-tuned model (Ollama) ↔ MCP server
- [ ] Model calls tools via text-based format, orchestrator parses and routes
- [ ] End-to-end demo: model designs letter using tool-augmented reasoning

### Phase 6: Visual UI
- [ ] Grid visualization (green=correct, red=extra, gray=missing)
- [ ] Side-by-side before/after comparison (per model)
- [ ] Full leaderboard wall (Ollama local + cloud + trained models)
- [ ] Live demo: tool calls visualized in real-time
- [ ] Static HTML/CSS/JS, deployable to GitHub Pages

### Phase 7: Write-up
- [ ] Blog post / white paper: "Spatial Reasoning in LLMs"
- [ ] Hugging Face model cards for fine-tuned models
- [ ] GitHub README with results, charts, and demo
- [ ] Portfolio presentation

## Experiment Matrix (2×2 per model)

|  | No tools | With tools |
|---|---|---|
| **No training** | Ollama baseline | Tool-augmented baseline |
| **Fine-tuned** | Spatial knowledge only | Spatial + tool-augmented |

Run all 4 cells for Qwen3-0.6B = 4 experiments.

## Key Metrics
- **IoU** (Intersection over Union) — primary metric
- **Precision** — what fraction of placed blocks are correct
- **Recall** — what fraction of reference blocks were placed
- **F1** — harmonic mean of precision and recall
- **Generalization** — performance on unseen letters (N-Z)
- **Thinking quality** — does `<think>` block show spatial reasoning?

## Competition Targets
| Model | Size | Capabilities | Design IoU (T) |
|---|---|---|---|
| kimi-k2.5 | 1T+ | thinking+vision+tools | 0.909 |
| gpt-oss-120b | 120B | thinking+tools | 0.909 |
| llama-3.1-70b | 70B | tools | 0.909 |
| mistral-small-3.1-24b | 24B | tools+vision | 0.909 |
| **Qwen3-0.6B (ours, pre-train)** | **0.6B** | **thinking+tools** | **0.066 avg (26 letters) → 0.909** |
