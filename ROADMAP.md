# Spatial LLM — Roadmap

## Research Question
Can small models (1B–3B) be fine-tuned to outperform 675B models on spatial reasoning tasks, and does baseline capability (tools, vision) affect trainability?

## Candidates

| Model | Params | Tools | Thinking | Vision | Baseline spatial IoU |
|---|---|---|---|---|---|
| gemma3:1b | 1.0B | No | No | No | 0.204 (full grid fill) |
| llama3.2:1b | 1.2B | Yes | No | No | 0.000 (4 random corners) |
| ministral-3:3b | 3.8B | Yes | No | Yes | 0.348 (thick rectangle) |

## Phases

### Phase 1: Benchmark (DONE — in nim-explorer)
- [x] Spatial design benchmark on 7x7 grid (letter T, design-only)
- [x] Tested 44 models on NIM (1B–675B)
- [x] Tested ministral-3:3b on Ollama Cloud
- [x] Key finding: non-monotonic scaling, 24B ties with 120B at IoU 0.909
- [x] Key finding: fine-tuning degrades spatial reasoning (Llama 3.1 70B variants)
- [x] Key finding: all sub-4B models completely fail

### Phase 2: Local baselines
- [ ] Install Ollama locally
- [ ] Pull 3 candidate models (gemma3:1b, llama3.2:1b, ministral-3:3b)
- [ ] Run spatial design benchmark locally on all 3
- [ ] Test tool calling (native + text-based) on all 3 locally
- [ ] Document "before" baselines with full JSON logs
- [ ] Migrate spatial_bench.py from nim-explorer (adapt for Ollama API)

### Phase 3: Training data generation
- [ ] Generate spatial training data (26 letters × augmentations)
- [ ] Generate tool-calling training data (tool use → spatial design workflow)
- [ ] Create train/test splits (train A-M, test N-Z for generalization)
- [ ] Format as chat completion JSONL for QLoRA

### Phase 4: Fine-tuning
- [ ] QLoRA fine-tune all 3 models on Google Colab (free T4)
- [ ] Train on spatial knowledge + text-based tool calling patterns
- [ ] Evaluate on held-out letters (N-Z)
- [ ] Compare: does tools/vision baseline help spatial fine-tuning?
- [ ] Publish fine-tuned models to Hugging Face

### Phase 5: MCP server
- [ ] Implement spatial tools as MCP server (check_row, count_blocks, score_design)
- [ ] Orchestrator connects fine-tuned model (Ollama) ↔ MCP server
- [ ] Model calls tools via text-based format, orchestrator parses and routes
- [ ] End-to-end demo: model designs letter using tool-augmented reasoning

### Phase 6: Visual UI
- [ ] Grid visualization (green=correct, red=extra, gray=missing)
- [ ] Side-by-side before/after comparison (per model)
- [ ] Full leaderboard wall (44 NIM models + 3 trained models)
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
| **No training** | Current baseline | Tool-augmented baseline |
| **Fine-tuned** | Spatial knowledge only | Spatial + tool-augmented |

Run all 4 cells for each of the 3 models = 12 experiments.

## Key Metrics
- **IoU** (Intersection over Union) — primary metric
- **Precision** — what fraction of placed blocks are correct
- **Recall** — what fraction of reference blocks were placed
- **F1** — harmonic mean of precision and recall
- **Generalization** — performance on unseen letters (N-Z)

## Competition Targets (from NIM benchmark)
| Model | Size | Design IoU (T) |
|---|---|---|
| openai/gpt-oss-120b | 120B | 0.909 |
| meta/llama-3.1-70b-instruct | 70B | 0.909 |
| qwen/qwen2.5-coder-32b-instruct | 32B | 0.909 |
| mistralai/mistral-small-3.1-24b-instruct | 24B | 0.909 |
| mistralai/mistral-large-3-675b-instruct | 675B | 0.727 |
