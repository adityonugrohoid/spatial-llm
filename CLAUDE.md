# Spatial LLM

## Overview
Research project investigating spatial reasoning in LLMs. Fine-tune small models (1B–3B) to outperform 675B models on spatial design tasks, using tool-augmented reasoning served via MCP.

Three candidate models with different baseline capabilities:
- **gemma3:1b** (1.0B) — no tools, no thinking, no vision (blank slate)
- **llama3.2:1b** (1.2B) — tools in template (Meta-trained tool calling)
- **ministral-3:3b** (3.8B) — tools + vision (perfect tool calling scores on Ollama Cloud)

## Tech Stack
- Python 3.12+ (scripts, training, MCP server)
- Ollama (local model serving, `ollama pull` + `ollama serve`)
- httpx (async HTTP client for API calls)
- rich (terminal output)
- python-dotenv (.env management)
- transformers + peft + bitsandbytes (QLoRA fine-tuning)
- Vanilla HTML/CSS/JS (visual dashboard, no build step)

## Architecture
```
scripts/spatial_bench.py  →  Benchmark (Ollama local / NIM cloud)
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
- `scripts/spatial_bench.py` — Spatial reasoning benchmark (design + build letters on 7x7 grid)
- `training/generate_data.py` — Generate spatial + tool-calling training data
- `training/train.py` — QLoRA fine-tuning script
- `mcp_server/spatial_tools.py` — MCP server exposing spatial tools
- `docs/index.html` — Visual dashboard with grid visualization
- `results/spatial/` — Benchmark result JSON files
- `results/baselines/` — Pre-training baseline results
- `ROADMAP.md` — Detailed phase-by-phase plan

## Commands
```bash
source .venv/bin/activate

# Pull candidate models locally
ollama pull gemma3:1b
ollama pull llama3.2:1b
ollama pull ministral-3:3b

# Run spatial benchmark (local Ollama)
python scripts/spatial_bench.py llama3.2:1b --letters T --mode design

# Run spatial benchmark (NIM cloud)
python scripts/spatial_bench.py meta/llama-3.2-1b-instruct --letters T --mode design --api nim

# Generate training data
python training/generate_data.py

# Run MCP server
python mcp_server/spatial_tools.py
```

## API Details
### Ollama (local)
- Base URL: `http://localhost:11434`
- OpenAI-compatible: `http://localhost:11434/v1/chat/completions`
- Native: `http://localhost:11434/api/chat`
- Model info: `POST /api/show` (capabilities, model_info, template)
- No auth needed for local

### Ollama Cloud
- Base URL: `https://ollama.com`
- Auth: `Authorization: Bearer $OLLAMA_API_KEY`
- OpenAI-compatible: `https://ollama.com/v1/chat/completions`
- Model library: `GET /api/tags` (32 curated models)
- Model detail: `POST /api/show` (capabilities, parameters, model_info)

### NIM (for benchmark baselines only)
- Base URL: `https://integrate.api.nvidia.com/v1`
- Auth: `Authorization: Bearer $NVIDIA_API_KEY`
- Rate limit: 40 RPM (free tier)

## Key Patterns
- All API calls use httpx async client with timeout handling
- Rate limiting: 1.5s delay for NIM, no limit needed for local Ollama
- Results saved to `results/` as JSON with full request/response logs
- Training data in JSONL format for compatibility with transformers
- MCP server uses text-based tool calling (model outputs `TOOL: name args`, server parses)

## Token Policy
- **Never limit tokens** — no `max_tokens`, `num_ctx`, `num_predict`, or any token cap
- Every model spends tokens differently; capping corrupts benchmark/training results
- Let model use API defaults for all token-related parameters

## Spatial Benchmark Design
- **7x7 grid**, coordinate system: x=column (0-6 left→right), y=row (0-6 bottom→top)
- **Two modes**: `--mode design` (single API call, model outputs coordinate list) and `--mode build` (multi-turn, model places blocks one by one)
- **Fairness**: guide once in system prompt, then only "OK"/error feedback — no coaching, no hidden filtering
- **Scoring**: IoU, precision, recall, F1 comparing model output vs reference
- **All 26 letters** A-Z supported, complexity 8-18 blocks

## Experiment Matrix
|  | No tools | With tools |
|---|---|---|
| **No training** | Current baseline | Tool-augmented baseline |
| **Fine-tuned** | Spatial knowledge only | Spatial + tool-augmented |

4 cells × 3 models = 12 experiments total.

## Prior Results (from nim-explorer)
- 44 models benchmarked on NIM (1B–675B)
- Top performers: gpt-oss-120b, llama-3.1-70b, qwen2.5-coder-32b, mistral-small-3.1-24b (all IoU 0.909)
- Non-monotonic scaling: 675B Mistral Large (0.727) beaten by 24B Mistral Small (0.909)
- Fine-tuning degrades spatial reasoning: Llama 3.1 70B variants drop from 0.909 to <0.353
- All sub-4B models completely fail (full grid fill or zero)

## Important Notes
- This repo is separate from nim-explorer (benchmark-only) and ollama-tool-calling-research (tool-calling-only)
- Ollama must be installed locally for model serving and training
- Fine-tuning happens on Google Colab (free T4), not locally
- Ollama registry manifests contain tool/thinking/vision info in template layers
- NIM API has no model metadata endpoint — Ollama's /api/show is far richer
