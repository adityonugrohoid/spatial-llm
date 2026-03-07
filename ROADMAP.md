# Spatial LLM — Roadmap

## Research Question
Can a 1.2B thinking model be fine-tuned to match a 1T+ model on spatial reasoning, demonstrating learned spatial understanding through chain-of-thought — not memorization?

## Environment
**Ollama-only** — all inference runs through Ollama (local + cloud). No NIM, no OpenAI, no other providers.

## Candidate Models

### Primary: LFM2.5-Thinking:1.2B (fine-tuning target — PIVOT from DeepSeek-R1:1.5B)
| Property | Value |
|---|---|
| Params | 1.2B |
| Capabilities | thinking (100% reliable), no native tools |
| HuggingFace | `liquid/lfm2.5-1.2b-thinking` |
| Ollama registry | `lfm2.5-thinking:1.2b` (GGUF, 731MB) |
| Ollama cloud | NOT available (registry-only) |
| Thinking | 0 loops in 36 runs, ~4K tokens avg, consistent |
| Tools | Via MCP orchestrator (text-pattern tool calls) |
| Pre-training | Avg IoU 0.126 on 26 letters, 0 zeros |
| Why | Smallest reliable thinking model; Liquid AI hybrid architecture avoids looping |

### Abandoned: DeepSeek-R1:1.5B
| Property | Value |
|---|---|
| Params | 1.5B |
| Problem | Loops ~33% even at recommended temp 0.6 (1/3 runs) |
| Temp 0.1 | 2/4 runs looped (50%) |
| Temp 0.6 | 1/3 runs looped (33%) — temperature helps but doesn't fix |

### Abandoned: Qwen3-0.6B
| Property | Value |
|---|---|
| Params | 751M (0.6B) |
| Capabilities | thinking + tools (native) |
| Problem | Intermittent thinking loops (20-50% of runs), 41K+ tokens |
| Root cause | Small model + low temperature → stable attractor (arxiv:2512.12895) |
| Qwen3-1.7B | Same issue, 20% loop rate on 10x test |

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

### Phase 2: Ollama baselines (DONE)
- [x] Cloud baselines: kimi-k2.5 (IoU 0.909), ministral-3:3b (IoU 0.130)
- [x] Candidate model selected: LFM2.5-Thinking:1.2B (after testing Qwen3, DeepSeek-R1)
- [x] Install Ollama locally on WSL2 (v0.17.7, RTX 4060 8GB)
- [x] 10x reliability test: 0/10 loops, avg IoU 0.222 on letter A
- [x] **26-letter baseline: avg IoU 0.126, 0 loops, 0 zeros (after re-runs)**

### Phase 3: Training data generation (DONE)
- [x] Generate spatial training data (13 letters A-M × 3 reasoning variants = 39 examples)
- [x] Include chain-of-thought reasoning in training examples (for qwen3 `<think>` blocks)
- [x] 3 reasoning styles: structured (parts), visual (row-by-row), analytical (strokes)
- [x] Create train/test splits (train A-M, test N-Z for generalization)
- [x] Format as chat completion JSONL for QLoRA
- [ ] Generate tool-calling training data (tool use → spatial design workflow) — deferred to Phase 5

### Phase 4: Fine-tuning (DONE)
- [x] Training script: `training/train.py` (QLoRA, 4-bit, LoRA r=16, SFTTrainer)
- [x] Colab notebook: `training/train_colab.ipynb` (10-step walkthrough)
- [x] Run QLoRA fine-tune locally on RTX 4060 (57s, loss 1.60→0.83, accuracy 71%→81%)
- [x] Convert fine-tuned weights to GGUF (Q8_0, 799MB) via `convert_hf_to_gguf.py`
- [x] Register in Ollama as `qwen3-spatial:0.6b` with full Modelfile (template + stop tokens)
- [x] Debug GGUF conversion issues — documented in `docs/training-lessons.md`
- [ ] Publish fine-tuned models to Hugging Face

### Phase 4b: Post-training benchmark (ABANDONED — Qwen3 loops)
- [x] Discovered Qwen3-0.6B thinking loops (20-50% of runs at temp 0.1)
- [x] Tested Qwen3-1.7B — also loops (20% of runs)
- [x] Tested DeepSeek-R1:1.5b — no loops, reliable thinking
- [x] Tested Granite3.3:2b — no loops, but no thinking output
- [x] Researched root cause — documented (arxiv:2512.12895, temperature fix)
- [x] **Decision: pivot to DeepSeek-R1:1.5b**

### Phase 4c: DeepSeek-R1 fine-tuning (ABANDONED — still loops at temp 0.6)
- [x] 10x reliability test on deepseek-r1:1.5b — loops 2/4 at temp 0.1, 1/3 at temp 0.6
- [x] Update benchmark temperature to 0.6 (now a CLI arg `--temperature`)
- [x] **Decision: pivot to LFM2.5-Thinking:1.2b** — 0 loops in 36 runs

### Phase 4d: LFM2.5 fine-tuning (CURRENT)
- [x] 10x reliability test on lfm2.5-thinking:1.2b — 0/10 loops, avg IoU 0.222
- [x] 26-letter pre-training baseline — avg IoU 0.126, 0 loops
- [ ] Regenerate training data for LFM2.5 format (with thinking)
- [ ] Fine-tune lfm2.5-thinking:1.2b on spatial data (QLoRA)
- [ ] Convert to GGUF, register in Ollama as `lfm2.5-spatial:1.2b`
- [ ] Benchmark all 26 letters post-training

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

Run all 4 cells for LFM2.5-Thinking:1.2B = 4 experiments.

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
| **LFM2.5-Thinking:1.2B (ours, pre-train)** | **1.2B** | **thinking** | **0.126 avg → 0.909** |
