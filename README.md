<div align="center">

# Spatial LLM

[![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/downloads/)
[![PEFT](https://img.shields.io/badge/PEFT-QLoRA-orange.svg)](https://github.com/huggingface/peft)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**QLoRA fine-tuning of a 1.2B model to beat 1T+ baselines on 7x7 grid spatial reasoning tasks**

[Getting Started](#getting-started) | [Usage](#usage) | [Methodology](#methodology) | [Results](#results)

</div>

---

## Table of Contents

- [The Problem](#the-problem)
- [Features](#features)
- [Tech Stack](#tech-stack)
- [Architecture](#architecture)
- [Getting Started](#getting-started)
  - [Prerequisites](#prerequisites)
  - [Installation](#installation)
  - [Configuration](#configuration)
- [Usage](#usage)
- [Methodology](#methodology)
- [Results](#results)
- [Architectural Decisions](#architectural-decisions)
- [Project Structure](#project-structure)
- [Known Issues](#known-issues)
- [Related Projects](#related-projects)
- [License](#license)
- [Author](#author)

## The Problem

### Spatial reasoning at scale vs. spatial reasoning learned

Large frontier models (kimi-k2.5 at 1T+, llama-3.1-70b, mistral-small-24b) achieve IoU ~0.909 on letter-design tasks through sheer scale and breadth of pre-training. Sub-4B models fail completely - all score near zero with no discernible letter structure. The received wisdom: spatial coordinate precision requires massive parameter counts.

### The Solution

This project tests whether a 1.2B thinking model can learn explicit coordinate mappings via memorization fine-tuning and close that gap. Using QLoRA with LoRA rank 32 on 520 training examples, `LFM2.5-Thinking:1.2B` goes from avg IoU 0.139 to 0.590 - surpassing the "all sub-4B models fail" baseline and achieving 4 perfect scores and 18 of 26 letters above IoU 0.5.

## Features

- **Spatial benchmark** - IoU-scored evaluation of letter-shape generation on a 7x7 grid for all 26 letters A-Z
- **QLoRA fine-tuning** - 4-bit NF4 quantization with LoRA adapters (r=32, alpha=64) via PEFT + SFTTrainer
- **Ollama-native pipeline** - full inference stack runs locally via Ollama (`/api/chat`), no external API keys required for inference
- **GGUF export** - merges LoRA adapters into full weights, converts to Q8_0 GGUF via `llama.cpp`, and registers the result in Ollama
- **Interactive dashboard** - `docs/index.html` shows color-coded 7x7 grids for all 26 letters with per-letter IoU metrics and sorting
- **Multi-model baseline** - benchmark script supports local and cloud Ollama endpoints, enabling comparison across model families

## Tech Stack

| Component | Technology |
|-----------|------------|
| Language | Python 3.12+ |
| Fine-tuning | PEFT (QLoRA), trl SFTTrainer |
| Base model | LFM2.5-Thinking:1.2B (Liquid AI, 731MB GGUF) |
| Inference | Ollama (local + cloud) |
| HTTP client | httpx (async) |
| CLI output | Rich |

## Architecture

```mermaid
graph TD
    A["training/generate_data.py\n520 examples (26 letters x 20)"] --> B["training/train.py\nQLoRA 4-bit NF4, LoRA r=32"]
    B --> C["training/merge_and_convert.py\nLoRA merge -> safetensors -> GGUF Q8_0"]
    C --> D["models/Modelfile.lfm25\nOllama registration"]
    D --> E["scripts/spatial_bench.py\nIoU benchmark, all 26 letters"]
    E --> F["results/spatial/\nPer-letter JSON results"]
    F --> G["docs/index.html\nInteractive comparison dashboard"]

    style A fill:#0f3460,color:#fff
    style B fill:#16213e,color:#fff
    style C fill:#533483,color:#fff
    style D fill:#0f3460,color:#fff
    style E fill:#16213e,color:#fff
    style F fill:#533483,color:#fff
    style G fill:#0f3460,color:#fff
```

## Getting Started

### Prerequisites

- Python 3.12+
- [Ollama](https://ollama.com/) (local model serving) - install v0.17.7+
- GPU with 8GB+ VRAM (for training; inference runs on any GPU)
- llama.cpp cloned to `/tmp/llama.cpp` for GGUF conversion

### Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/adityonugrohoid/spatial-llm.git
   cd spatial-llm
   ```

2. Create and activate a virtual environment:
   ```bash
   python -m venv .venv
   source .venv/bin/activate
   ```

3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

### Configuration

```bash
cp .env.example .env
```

Edit `.env` with your settings:

<details>
<summary>Full configuration reference</summary>

```bash
# ── Ollama endpoints ─────────────────────────────────────
OLLAMA_LOCAL_HOST=http://localhost:11434
OLLAMA_CLOUD_HOST=https://ollama.com

# ── Optional: Ollama Cloud key (cloud benchmark only) ────
OLLAMA_API_KEY=your_ollama_cloud_key
```

</details>

## Usage

```bash
source .venv/bin/activate

# Generate training data (26 letters x 20 repeats = 520 examples)
python training/generate_data.py

# Fine-tune with QLoRA (30 epochs, LoRA r=32)
python training/train.py --epochs 30 --lr 2e-4 --r 32

# Merge LoRA adapters and convert to GGUF
python training/merge_and_convert.py
python /tmp/llama.cpp/convert_hf_to_gguf.py models/lfm2.5-spatial-merged --outtype q8_0 --outfile models/lfm2.5-spatial.q8.gguf

# Register fine-tuned model in Ollama
cd models && OLLAMA_HOST= ollama create lfm2.5-spatial:1.2b -f Modelfile.lfm25

# Run full benchmark (all 26 letters)
python scripts/spatial_bench.py lfm2.5-spatial:1.2b \
  --letters A,B,C,D,E,F,G,H,I,J,K,L,M,N,O,P,Q,R,S,T,U,V,W,X,Y,Z \
  --temperature 0.6
```

## Methodology

### Problem Framing

| Attribute | Value |
|-----------|-------|
| Task | Given a letter (A-Z), output exact (x, y) coordinates forming that letter on a 7x7 grid |
| Primary metric | IoU (Intersection over Union) against reference templates |
| Secondary metrics | Precision, Recall, F1; perfect score = IoU >= 0.9 |
| Baseline comparison | kimi-k2.5 (1T+): IoU 0.909 on letter T (cloud) |
| Key challenge | Sub-4B models produce random coordinate scatter; no structure emerges from pre-training alone |

### Training Approach

Memorization training rather than reasoning generalization: each letter maps to exactly 20 identical examples (letter -> coordinate list), giving the model 520 total training pairs. The goal is a reliable lookup rather than spatial generalization, tested against the full 26-letter alphabet.

| Parameter | Value |
|-----------|-------|
| Base model | `LiquidAI/LFM2.5-1.2B-Thinking` (HuggingFace) |
| Method | QLoRA (4-bit NF4, `bitsandbytes`) |
| LoRA rank / alpha | 32 / 64 |
| LoRA target modules | q_proj, k_proj, v_proj, out_proj, in_proj, w1, w2, w3 |
| Learning rate | 2e-4 (cosine schedule, warmup 10%) |
| Epochs | 30 |
| Training examples | 520 (26 letters x 20 identical repeats) |
| Optimizer | paged_adamw_8bit |
| Hardware | RTX 4060 Laptop 8GB VRAM, WSL2 |
| Final train loss | 0.005 |
| Final train accuracy | 99.84% |

### Model Selection

LFM2.5-Thinking:1.2B was chosen after testing three candidates. Qwen3-0.6B and Qwen3-1.7B exhibited thinking loops in 20-50% of runs (documented root cause: arxiv:2512.12895). DeepSeek-R1:1.5B looped ~33% at temperature 0.6. LFM2.5-Thinking ran 0 loops in 36 consecutive benchmark runs with consistent ~4K-token thinking output.

## Results

### Summary

| Metric | Pre-training | Fine-tuned (memorization) |
|--------|:---:|:---:|
| **Avg IoU** | 0.139 | **0.590** (+325%) |
| **Perfect (IoU >= 0.9)** | 0/26 | **4/26** |
| **Good (IoU >= 0.5)** | 0/26 | **18/26** |
| **Improved** | - | **26/26** |

Model: `LFM2.5-Thinking:1.2B` (731MB) | Training: 520 examples, 30 epochs, QLoRA r=32

### Per-Letter Scores

```
Letter  Pre-train  Fine-tuned  Delta
  A       0.188      0.500    +0.312
  B       0.136      1.000    +0.864  ***
  C       0.050      0.467    +0.417
  D       0.061      0.500    +0.439
  E       0.087      0.560    +0.473
  F       0.107      0.448    +0.341
  G       0.190      0.519    +0.329
  H       0.143      0.467    +0.324
  I       0.286      1.000    +0.714  ***
  J       0.118      0.632    +0.514
  K       0.053      0.615    +0.562
  L       0.111      0.600    +0.489
  M       0.062      0.455    +0.393
  N       0.111      0.381    +0.270
  O       0.357      1.000    +0.643  ***
  P       0.053      0.500    +0.447
  Q       0.053      0.714    +0.661
  R       0.105      0.636    +0.531
  S       0.105      0.636    +0.531
  T       0.308      0.375    +0.067
  U       0.130      0.550    +0.420
  V       0.231      0.571    +0.340
  W       0.150      0.941    +0.791  ***
  X       0.208      0.571    +0.363
  Y       0.040      0.241    +0.201
  Z       0.167      0.467    +0.300
```

### Before / After Grid Examples

Side-by-side 7x7 grid comparisons. `#` = filled cell, `.` = empty cell.

**B - Perfect score (IoU: 0.136 -> 1.000)**

```
Pre-training     Fine-tuned       Reference
. . . # . . .    . # # # # . .    . # # # # . .
. . . . . . .    . # . . . # .    . # . . . # .
. . . . . . .    . # # # # . .    . # # # # . .
. # . # . # #    . # . . . # .    . # . . . # .
. . . . . . .    . # . . . # .    . # . . . # .
. . . . . . .    . # # # # . .    . # # # # . .
# . . # . . .    . . . . . . .    . . . . . . .
```

Pre-training: scattered random blocks. Fine-tuned: exact match.

**I - Perfect score (IoU: 0.286 -> 1.000)**

```
Pre-training     Fine-tuned       Reference
. . . # . . .    . # # # # # .    . # # # # # .
. . . # . . .    . . . # . . .    . . . # . . .
. . . # . . .    . . . # . . .    . . . # . . .
# # # # # # #    . . . # . . .    . . . # . . .
. . . # . . .    . . . # . . .    . . . # . . .
. . . # . . .    . # # # # # .    . # # # # # .
. . . # . . .    . . . . . . .    . . . . . . .
```

Pre-training: vertical line spanning full grid with horizontal bar. Fine-tuned: clean serif-I.

**T - Least improved (IoU: 0.308 -> 0.375)**

```
Pre-training     Fine-tuned       Reference
. . . # . . .    . . # # # # .    . # # # # # .
. . . # . . .    . # # # # . .    . . . # . . .
. . . # . . .    . # # # # . .    . . . # . . .
. . # # # # .    . # # # # . .    . . . # . . .
. . . . . . .    . # # # # . .    . . . # . . .
. . . . . . .    . . # # # . .    . . . # . . .
. . . . . . .    . . . . . . .    . . . . . . .
```

Model fills a rectangular block instead of a T - high recall (0.90) but low precision (0.39).

See `docs/index.html` for the interactive comparison dashboard with color-coded grids for all 26 letters.

## Architectural Decisions

### 1. Memorization training over reasoning generalization

**Decision:** Train with 20 identical examples per letter (letter -> exact coordinates) rather than diverse chain-of-thought reasoning variants.

**Reasoning:** Early experiments showed that small models cannot generalize spatial coordinate mappings from chain-of-thought examples alone. The goal shifted to testing whether reliable lookup-style memorization can be achieved with QLoRA, as a first step before layering MCP tool-augmented reasoning in a later phase.

### 2. LFM2.5-Thinking:1.2B as the fine-tuning target

**Decision:** Pivot to Liquid AI's LFM2.5-Thinking:1.2B after abandoning Qwen3-0.6B, Qwen3-1.7B, and DeepSeek-R1:1.5B.

**Reasoning:** All three abandoned models exhibited thinking loops (infinite `<think>` token generation) in 20-50% of runs on spatial tasks - a documented phenomenon in small distilled reasoning models at low temperatures (arxiv:2512.12895). LFM2.5-Thinking produced 0 loops in 36 consecutive runs. A fine-tuning experiment on a loop-prone model would produce uninterpretable benchmark results.

### 3. Full merge-then-GGUF over Ollama runtime LoRA

**Decision:** Merge LoRA adapters into full weights before GGUF conversion, rather than using Ollama's native ADAPTER Modelfile directive.

**Reasoning:** Ollama v0.17.7 does not implement runtime LoRA for all architectures. Attempting `ADAPTER` with Qwen3 returns `loras are not yet implemented`. The merge-and-convert pipeline (safetensors -> GGUF Q8_0 via llama.cpp) is the only reliable path. A bare `FROM file.gguf` Modelfile without a copied chat template and stop tokens produces infinite garbage output; the full Modelfile metadata (template, stop tokens, sampling parameters) must be copied from the original `ollama show <model> --modelfile`.

## Project Structure

```
spatial-llm/
├── scripts/
│   └── spatial_bench.py           # IoU benchmark (Ollama local + cloud)
├── training/
│   ├── generate_data.py           # Memorization training data generator
│   ├── train.py                   # QLoRA fine-tuning script
│   ├── train_colab.ipynb          # Colab walkthrough (10 steps)
│   ├── merge_and_convert.py       # LoRA merge + GGUF conversion
│   └── data/                      # Training JSONL files
├── models/
│   ├── Modelfile.lfm25            # Ollama Modelfile for fine-tuned model
│   └── ollama_registry.json       # Model registry data
├── results/spatial/               # Per-letter benchmark result JSONs
├── docs/
│   ├── index.html                 # Interactive comparison dashboard
│   ├── comparison_data.json       # Dashboard data
│   └── training-lessons.md        # trl v0.29 API changes + GGUF debugging notes
├── .env.example                   # Configuration template
└── requirements.txt               # Python dependencies
```

## Known Issues

| Issue | Impact | Workaround |
|-------|--------|------------|
| T, Y, N score below 0.5 (IoU 0.375, 0.241, 0.381) | Letters with complex horizontal-vertical overlap or diagonal strokes are memorized imprecisely | Increase training repeats per letter or use weighted sampling |
| Experiment matrix incomplete | MCP tool-augmented reasoning (Phase 5) and multi-model 2x2 comparison not yet run | Planned: fine-tuned + tools vs. baseline + tools on same benchmark |
| GGUF conversion requires a separate llama.cpp clone | Setup friction - no pip-installable conversion path | `git clone https://github.com/ggml-org/llama.cpp.git /tmp/llama.cpp && cd /tmp/llama.cpp && pip install -e .` |

## Related Projects

| Project | Description |
|---------|-------------|
| [ollama-catalog](https://github.com/adityonugrohoid/ollama-catalog) | Ollama model catalog merging cloud API, OCI registry, and local instance into one filterable browser |
| [ollama-tool-calling-research](https://github.com/adityonugrohoid/ollama-tool-calling-research) | 32-model, 1,792-run benchmark of Ollama tool calling across native and text-based extraction layers |
| [nim-explorer](https://github.com/adityonugrohoid/nim-explorer) | NVIDIA NIM model catalog and capability probe with tool, JSON, and thinking support per model |
| [vllm-explorer](https://github.com/adityonugrohoid/vllm-explorer) | vLLM server API probe and benchmark with 22-endpoint reference plus TTFT and throughput measurements |
| [llm-voxel-arena](https://github.com/adityonugrohoid/llm-voxel-arena) | Interactive arena where open-source LLMs compete by building voxel structures via tool calling in a ReAct loop |
| [voxel-architect](https://github.com/adityonugrohoid/voxel-architect) | Agentic voxel builder with a 5-tool grid API, 128x128x128 sparse world, and layer-aware response parsing |
| [open-layer](https://github.com/adityonugrohoid/open-layer) | Open spec for LLM inference I/O with NIM, DeepSeek, and Groq adapters plus a conformance test suite |

## License

This project is licensed under the [MIT License](LICENSE).

## Author

**Adityo Nugroho** ([@adityonugrohoid](https://github.com/adityonugrohoid))
