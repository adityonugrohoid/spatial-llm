# Spatial LLM

## Overview
Research project investigating spatial reasoning in LLMs. Fine-tune a 0.6B model to outperform 1T+ models on spatial design tasks, using tool-augmented reasoning served via MCP.

**Ollama-only environment** — all inference (local + cloud) goes through Ollama APIs. No NIM, no OpenAI, no other providers.

## Candidate Model: Qwen3-0.6B
- **Params**: 751M (0.6B) — ~1,400x smaller than kimi-k2.5 (1T+)
- **Capabilities**: thinking + tools (no vision) — can reason via native `<think>` blocks
- **HuggingFace**: `Qwen/Qwen3-0.6B` (safetensors, 1.5GB) — Base + Instruct variants
- **Ollama registry**: `qwen3:0.6b` (GGUF Q4_K_M, 520MB) — family `qwen3`, template has `<think>` + `.Tools`
- **NOT on Ollama cloud** — plain `qwen3` family is registry-only, requires local Ollama
- **Why this model**: native thinking + tools enables learned spatial reasoning and MCP tool calling, small enough for QLoRA on free Colab T4, strong research signal for generalization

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
- `results/catalog/catalog.json` — 392 models, cloud entries have capabilities, registry entries have raw template
- `results/catalog/registry_blobs.json` — 378 raw blob entries (template, config, params, license, projector)
- `results/catalog/catalog.html` — Browsable HTML dashboard with source filters
- `models/ollama_library.json` — 214 models with 391 curated size tags (registry probe input)
- `results/spatial/` — Benchmark result JSON files (full request/response logs)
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
- Benchmark uses OpenAI-compatible endpoint (`/v1/chat/completions`) for both local and cloud
- Benchmark is completion-only chat — no native tool calling, no structured output

## Token Policy
- **Never limit tokens** — no `max_tokens`, `num_ctx`, `num_predict`, or any token cap
- Every model spends tokens differently; capping corrupts benchmark/training results
- Let model use API defaults for all token-related parameters
- `chat()` sends only `model`, `messages`, `temperature` — nothing else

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
### Qwen3-0.6B Pre-training Baseline (26 letters, local)
- **Average IoU: 0.066** across all 26 letters
- **Best: T (0.261), F (0.250), Y (0.235), V (0.211)**
- **11/26 letters scored IoU 0.0** (total failure)
- **385K total tokens** — thinking loops on complex letters (A, G, O, P, Q, R, U, W hit 41K tokens each)
- Dominant failure: draws a + (cross) shape for everything (horizontal bar at y=3 + vertical at x=3)
- Thinking loops: model gets stuck repeating the same reasoning endlessly on harder letters

### Ollama Cloud (reference)
- kimi-k2.5 (1T+, thinking+vision+tools): IoU **0.909** on T — the target to beat
- ministral-3:3b (3.8B, tools+vision): IoU **0.130** on T

### NIM Historical (from nim-explorer, reference only)
- 44 models benchmarked (1B–675B)
- Top: gpt-oss-120b, llama-3.1-70b, qwen2.5-coder-32b, mistral-small-3.1-24b (all IoU 0.909)
- Non-monotonic scaling: 675B Mistral Large (0.727) beaten by 24B Mistral Small (0.909)
- Fine-tuning degrades spatial: Llama 3.1 70B variants drop from 0.909 to <0.353
- All sub-4B models completely fail

## Important Notes
- **Ollama-only**: no NIM, no OpenAI — all inference via Ollama local or cloud
- This repo is separate from nim-explorer (historical benchmarks) and ollama-tool-calling-research (tool-calling research)
- **Ollama installed** — v0.17.7 on WSL2, RTX 4060 8GB VRAM. `unset OLLAMA_HOST` in `~/.bashrc` to prevent CLI routing to cloud.
- qwen3:0.6b pulled locally (522MB). Plain `qwen3` family is registry-only (not on cloud).
- Fine-tuning happens on Google Colab (free T4), not locally
- Cloud `/api/show` is the ONLY authoritative source for model capabilities — registry detection is partial
- **Cloud limitation**: only 32 curated models served. Small registry models (qwen3:0.6b, smollm2:135m, etc.) return 404 on cloud `/api/show` and `/v1/chat/completions`
