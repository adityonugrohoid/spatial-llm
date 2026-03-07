# Spatial LLM

## Overview
Research project investigating spatial reasoning in LLMs. Fine-tune a 1.2B model to outperform 1T+ models on spatial design tasks, using tool-augmented reasoning served via MCP.

**Ollama-only environment** — all inference (local + cloud) goes through Ollama APIs. No NIM, no OpenAI, no other providers.

## Candidate Model: LFM2.5-Thinking:1.2B (PIVOT from DeepSeek-R1:1.5B)
- **Ollama**: `lfm2.5-thinking:1.2b` (GGUF, 731MB) — Liquid AI on-device reasoning model
- **Capabilities**: thinking (100% reliable, 0 loops in 36 runs), no native tools (tools via MCP orchestrator)
- **Why this model**: smallest reliable thinking model, 0/36 loops, consistent ~4K tokens, 731MB
- **Pre-training baseline**: avg IoU 0.126 on all 26 letters, 0 zeros after re-runs
- **Previous candidates**: Qwen3-0.6B (loops 20-50%), DeepSeek-R1:1.5b (loops ~33% even at temp 0.6)
- **Tools via MCP**: model learns text-pattern tool calls, orchestrator connects to MCP server

## Thinking Loop Problem (Qwen3 + DeepSeek-R1 Abandoned)
- **Qwen3-0.6B loops 20-50%** of runs on spatial tasks — infinite thinking, 41K+ tokens, never finishes
- **Qwen3-1.7B loops ~20%** of runs — same family, same problem, less frequent
- **DeepSeek-R1:1.5b loops ~33%** even at temp 0.6 (1/3 runs at temp 0.6, 2/4 at temp 0.1)
- **Root cause**: well-documented phenomenon — small distilled reasoning models converge to stable attractors at low temperatures (arxiv:2512.12895)
- **Temperature fix**: helps but doesn't eliminate — DeepSeek-R1 still loops at recommended temp 0.6
- **LFM2.5-Thinking:1.2b**: 0 loops in 36 runs — Liquid AI's architecture avoids the looping problem
- **Granite3.3:2b**: no loops but doesn't produce thinking blocks on spatial tasks

Use `results/catalog/catalog.json` and `results/catalog/registry_blobs.json` for local internal analysis.

## Tech Stack
- Python 3.12+ (scripts, training, MCP server)
- Ollama (local model serving + cloud inference)
- httpx (async HTTP client for API calls)
- rich (terminal output)
- python-dotenv (.env management)
- transformers + peft + bitsandbytes (QLoRA fine-tuning)
- Vanilla HTML/CSS/JS (visual dashboard, no build step)

## Architecture
```
scripts/spatial_bench.py  →  Benchmark (Ollama local + cloud)
scripts/model_catalog.py  →  Model catalog (cloud + local + registry)
                                    ↓
training/generate_data.py →  Training data (JSONL)
training/train.py         →  QLoRA fine-tune (Colab T4)
                                    ↓
models/                   →  Fine-tuned model weights
                                    ↓
mcp_server/               →  Spatial tools as MCP endpoints
                                    ↓
docs/index.html           →  Visual dashboard (GitHub Pages)
```

## Key Files
- `scripts/spatial_bench.py` — Spatial reasoning benchmark (design letters on 7x7 grid)
- `scripts/model_catalog.py` — Generates model catalog from cloud + local + registry (JSON + HTML)
- `scripts/fetch_ollama_registry.py` — Raw OCI registry blob fetcher
- `docs/ollama-api-guide.md` — Complete Ollama API reference (CLI, REST, OCI registry)
- `docs/training-lessons.md` — Training and GGUF conversion lessons learned
- `results/catalog/catalog.json` — 392 models, cloud entries have capabilities, registry entries have raw template
- `results/catalog/registry_blobs.json` — 378 raw blob entries (template, config, params, license, projector)
- `results/catalog/catalog.html` — Browsable HTML dashboard with source filters
- `models/ollama_library.json` — 214 models with 391 curated size tags (registry probe input)
- `models/Modelfile` — Ollama Modelfile for fine-tuned GGUF (includes full Qwen3 chat template + stop tokens)
- `models/qwen3-0.6b-spatial.q8.gguf` — Fine-tuned model in Q8_0 quantization (799MB)
- `results/spatial/` — Benchmark result JSON files (full request/response logs + grids)
- `training/generate_data.py` — Generates spatial training JSONL with chain-of-thought reasoning
- `training/train.py` — QLoRA fine-tuning script (4-bit quant, LoRA r=16, SFTTrainer)
- `training/train_colab.ipynb` — Step-by-step Colab notebook for fine-tuning on free T4
- `training/data/spatial_train.jsonl` — 39 training examples (A-M × 3 reasoning variants)
- `training/data/spatial_test.jsonl` — 13 test examples (N-Z, held out for generalization)
- `ROADMAP.md` — Detailed phase-by-phase plan

## Commands
```bash
source .venv/bin/activate

# Run spatial benchmark (Ollama Cloud)
python scripts/spatial_bench.py ministral-3:3b --letters T --api cloud

# Run spatial benchmark (Ollama local, requires ollama installed)
python scripts/spatial_bench.py llama3.2:1b --letters T

# Batch run candidates
python scripts/spatial_bench.py --batch --letters T --api cloud

# Generate model catalog (cloud + registry, no local ollama needed)
python scripts/model_catalog.py --source cloud --source registry

# Generate model catalog (all 3 sources)
python scripts/model_catalog.py

# Generate training data
python training/generate_data.py

# Fine-tune (locally or on Colab)
python training/train.py --epochs 3 --lr 2e-4
```

## Ollama API Details

### Local (`localhost:11434`)
- Base URL: `http://localhost:11434` (env: `OLLAMA_LOCAL_HOST`)
- OpenAI-compatible: `/v1/chat/completions`
- Native: `/api/chat`
- Model info: `POST /api/show` (capabilities, model_info, template)
- No auth needed

### Cloud (`ollama.com`)
- Base URL: `https://ollama.com` (env: `OLLAMA_CLOUD_HOST`)
- Auth: `Authorization: Bearer $OLLAMA_API_KEY`
- OpenAI-compatible: `/v1/chat/completions`
- Model library: `GET /api/tags` (32 curated models)
- Model detail: `POST /api/show` (capabilities, parameters, model_info)

### OCI Registry (`registry.ollama.ai`)
- Capability discovery without downloading models
- Manifest: `GET /v2/library/{model}/manifests/{tag}`
- Config blob in `manifest.config` (NOT in layers — older models may also have it as a layer)
- Template layer for tool/thinking detection; vision detection is partial
- Raw blob data stored in `results/catalog/registry_blobs.json`

### Registry Capability Detection Limitations
- **Tools**: detectable from template markers (`.Tools`, `[AVAILABLE_TOOLS]`)
- **Thinking**: detectable from template (`<think>`) or config `renderer`/`parser` containing "thinking"
- **Vision**: UNRELIABLE from registry alone — many vision models lack template markers, no projector layer, no `clip` in families. Cloud `/api/show` is the only authoritative source for vision.
- Newer models (qwen3-vl, qwen3.5) have NO template layer — they use `renderer`/`parser` config fields instead

### Endpoint Comparison
| Feature | `/api/chat` (Native) | `/v1/chat/completions` (OpenAI) |
|---------|---------------------|-------------------------------|
| Tool result role | `"tool"` with `tool_name` | `"tool"` with `tool_call_id` |
| Tool call args | Object (parsed) | String (JSON-encoded) |
| Response shape | `message` top level | `choices` array |
| Metrics | `eval_count`, durations | `usage` (token counts only) |
| JSON mode | `format` with JSON schema | `response_format` |
| Thinking | `think: true` | Not exposed |

## Key Patterns
- All API calls use httpx async client with `timeout=None` (unlimited)
- Cloud requests include `Authorization: Bearer` header
- Results saved to `results/` as JSON with full request/response logs
- Training data in JSONL format for compatibility with transformers
- MCP server uses text-based tool calling (model outputs `TOOL: name args`, server parses)
- Benchmark uses **native `/api/chat`** for local, **OpenAI `/v1/chat/completions`** for cloud
- Benchmark exposes thinking blocks in output and saves `thinking_raw` in result JSON
- Result JSON includes `design_grid` and `reference_grid` (visual 7x7 grid representations)
- Benchmark is completion-only chat — no native tool calling, no structured output

## Token Policy
- **Never limit tokens** — no `max_tokens`, `num_ctx`, `num_predict`, or any token cap
- Every model spends tokens differently; capping corrupts benchmark/training results
- Let model use API defaults for all token-related parameters

## Temperature Policy
- **Thinking models**: use temperature **0.6** (DeepSeek recommended range 0.5-0.7)
- **Non-thinking models**: use temperature **0.1** (deterministic output)
- Low temperature (0.1) causes thinking loops in small reasoning models — documented in arxiv:2512.12895

## Spatial Benchmark Design
- **7x7 grid**, coordinate system: x=column (0-6 left→right), y=row (0-6 bottom→top)
- **Prompt grounding**: "(0,0) is bottom-left, (6,6) is top-right", "Center your letter on the grid"
- **Design mode**: single API call, model outputs coordinate list between DESIGN/END markers
- **Parser**: extracts coords only from DESIGN/END block (falls back to full text), filters out-of-bounds
- **Fairness**: guide once in system prompt, then minimal user message "Design the letter." — no coaching
- **Scoring**: IoU, precision, recall, F1 comparing model output vs reference
- **All 26 letters** A-Z supported, complexity 8 (Y) to 18 (B, G) blocks
- **Skip existing**: batch mode skips models+letters already saved in `results/spatial/`

## Experiment Matrix
|  | No tools | With tools |
|---|---|---|
| **No training** | Current baseline | Tool-augmented baseline |
| **Fine-tuned** | Spatial knowledge only | Spatial + tool-augmented |

4 cells × N models = experiments total.

## Prior Results
### LFM2.5-Thinking:1.2B Pre-training Baseline (26 letters, local)
- **Average IoU: 0.126** across all 26 letters (temp 0.6, native `/api/chat`)
- **Best: O (0.357), I (0.286), V (0.231), X (0.208)**
- **0/26 zeros** after re-runs (5 initial zeros all resolved on retry)
- **~4K tokens avg** per letter, consistent, no loops
- 10x reliability test on letter A: 0/10 loops, avg IoU 0.222

### Qwen3-0.6B Pre-training Baseline (26 letters, local — OLD, abandoned)
- **Average IoU: 0.066** — thinking loops on complex letters, 11/26 zeros
- Abandoned due to 20-50% loop rate

### Qwen3 Training Results (ABANDONED)
- QLoRA on RTX 4060, 39 examples, 3 epochs, 57 seconds
- Loss 1.60 → 0.83, accuracy 71% → 81% — but model learned format, not spatial knowledge
- Both base and fine-tuned models loop intermittently

### Ollama Cloud (reference)
- kimi-k2.5 (1T+, thinking+vision+tools): IoU **0.909** on T — the target to beat
- ministral-3:3b (3.8B, tools+vision): IoU **0.130** on T

### NIM Historical (from nim-explorer, reference only)
- 44 models benchmarked (1B–675B)
- Top: gpt-oss-120b, llama-3.1-70b, qwen2.5-coder-32b, mistral-small-3.1-24b (all IoU 0.909)
- Non-monotonic scaling: 675B Mistral Large (0.727) beaten by 24B Mistral Small (0.909)
- Fine-tuning degrades spatial: Llama 3.1 70B variants drop from 0.909 to <0.353
- All sub-4B models completely fail

## GGUF Conversion for Ollama
- **Pipeline**: LoRA adapter → `merge_and_unload()` → full model → `convert_hf_to_gguf.py` → GGUF → `ollama create -f Modelfile`
- **Critical**: bare `FROM file.gguf` Modelfile produces garbage — must include TEMPLATE, stop tokens, and sampling parameters
- **Copy metadata from original model**: `ollama show qwen3:0.6b --modelfile` → paste TEMPLATE + PARAMETER blocks into your Modelfile
- **Ollama LoRA limitation**: v0.17.7 returns "loras are not yet implemented" for Qwen3 — must use full merge approach
- **GGUF format version**: `convert_hf_to_gguf.py` produces compatible files even across llama.cpp version gaps — not a real issue
- See `docs/training-lessons.md` for full debugging story and symptom → diagnosis guide

## Important Notes
- **Ollama-only**: no NIM, no OpenAI — all inference via Ollama local or cloud
- This repo is separate from nim-explorer (historical benchmarks) and ollama-tool-calling-research (tool-calling research)
- **Ollama installed** — v0.17.7 on WSL2, RTX 4060 8GB VRAM. `unset OLLAMA_HOST` in `~/.bashrc` to prevent CLI routing to cloud.
- qwen3:0.6b pulled locally (522MB). qwen3-spatial:0.6b registered locally (Q8_0, 799MB). Plain `qwen3` family is registry-only (not on cloud).
- Fine-tuning ran locally on RTX 4060 (8GB VRAM) — Colab not needed for sub-1B models with QLoRA
- Cloud `/api/show` is the ONLY authoritative source for model capabilities — registry detection is partial
- **Cloud limitation**: only 32 curated models served. Small registry models (qwen3:0.6b, smollm2:135m, etc.) return 404 on cloud `/api/show` and `/v1/chat/completions`
- **Native endpoint for local**: benchmark uses `/api/chat` for local inference (handles `<think>` blocks properly). OpenAI endpoint causes infinite thinking loops on thinking models.
