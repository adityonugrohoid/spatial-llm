<div align="center">

# Spatial LLM

[![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**Fine-tuning a 1.2B model to outperform 1T+ models on spatial design tasks.**

[Results](#results) | [Before / After](#before--after) | [Getting Started](#getting-started) | [Architecture](#architecture)

</div>

---

## Overview

Research project investigating spatial reasoning in LLMs. A 1.2B parameter model (LFM2.5-Thinking) is fine-tuned with QLoRA using a memorization training strategy to learn precise spatial coordinate mappings on a 7x7 grid.

The benchmark task: given a letter (A-Z), output the exact (x, y) coordinates that form that letter on a 7x7 grid. Scored by IoU (Intersection over Union) against reference templates.

## Results

| Metric | Pre-training | Fine-tuned (memorization) |
|--------|:---:|:---:|
| **Avg IoU** | 0.139 | **0.590** (+325%) |
| **Perfect (IoU >= 0.9)** | 0/26 | **4/26** |
| **Good (IoU >= 0.5)** | 0/26 | **18/26** |
| **Improved** | -- | **26/26** |
| **Zero scores** | 0/26 | 0/26 |

Model: `LFM2.5-Thinking:1.2B` (731MB) | Training: 520 examples, 30 epochs, QLoRA r=32

### Full Letter Scores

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

## Before / After

Side-by-side 7x7 grid comparisons. `#` = filled cell, `.` = empty cell.

### B — Perfect score (IoU: 0.136 -> 1.000)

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

### I — Perfect score (IoU: 0.286 -> 1.000)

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

### W — Near-perfect (IoU: 0.150 -> 0.941)

```
Pre-training     Fine-tuned       Reference
. . . . . . .    . # . . . # .    . # . . . # .
. . . . . . .    . # . . . # .    . # . . . # .
. . . . . . .    . # . # . # .    . # . # . # .
# # # # # # #    . # . # . # .    . # . # . # .
. . . . . . .    . # # . # # .    . # # . # # .
. . . . . . .    . . # . # # .    . . # . # . .
. . . . . . .    . . . . . . .    . . . . . . .
```

Pre-training: single horizontal bar. Fine-tuned: 1 block off from perfect.

### Q — Strong improvement (IoU: 0.053 -> 0.714)

```
Pre-training     Fine-tuned       Reference
. . . # . . .    . . # # # # .    . . # # # . .
. . . . . . .    . # . . . # .    . # . . . # .
. . . . . . .    . # . . . # .    . # . . . # .
# . . . . . #    . # # . # # .    . # . . # # .
. . . . . . .    . # # # . # .    . # . . . # .
. . . . . . .    . . # # # # .    . . # # # . .
. . . # . . .    . . . . . . .    . . . . . # .
```

Pre-training: 3 isolated dots. Fine-tuned: recognizable Q shape, slightly wide.

### T — Least improved (IoU: 0.308 -> 0.375)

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

Model fills a rectangular block instead of a T — high recall (0.90) but low precision (0.39).

### Visual Dashboard

Open `docs/index.html` for an interactive comparison of all 26 letters with color-coded grids, sorting, and per-letter metrics.

## Getting Started

### Prerequisites

- Python 3.12+
- [Ollama](https://ollama.com/) (local model serving)
- GPU with 8GB+ VRAM (for training; inference runs on any GPU)

### Installation

```bash
git clone https://github.com/adityonugrohoid/spatial-llm.git
cd spatial-llm

python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Configuration

```bash
cp .env.example .env
```

<details>
<summary>Environment variables</summary>

```bash
OLLAMA_API_KEY=your_ollama_cloud_key   # For cloud benchmarks
OLLAMA_LOCAL_HOST=http://localhost:11434
OLLAMA_CLOUD_HOST=https://ollama.com
```

</details>

## Usage

```bash
source .venv/bin/activate

# Generate training data (26 letters x 20 repeats = 520 examples)
python training/generate_data.py

# Fine-tune with QLoRA
python training/train.py --epochs 30 --lr 2e-4 --r 32

# Merge LoRA + convert to GGUF + register in Ollama
python training/merge_and_convert.py
python /tmp/llama.cpp/convert_hf_to_gguf.py models/lfm2.5-spatial-merged --outtype q8_0 --outfile models/lfm2.5-spatial.q8.gguf
cd models && OLLAMA_HOST= ollama create lfm2.5-spatial:1.2b -f Modelfile.lfm25

# Run benchmark (all 26 letters)
python scripts/spatial_bench.py lfm2.5-spatial:1.2b --letters A,B,C,D,E,F,G,H,I,J,K,L,M,N,O,P,Q,R,S,T,U,V,W,X,Y,Z --temperature 0.6
```

## Architecture

```
scripts/spatial_bench.py  -->  Benchmark (Ollama local + cloud)
                                     |
training/generate_data.py -->  Training data (JSONL, memorization pattern)
training/train.py         -->  QLoRA fine-tune (4-bit, LoRA r=32)
                                     |
training/merge_and_convert.py  Merge LoRA --> safetensors --> GGUF
                                     |
models/Modelfile.lfm25    -->  Ollama model registration
                                     |
docs/index.html           -->  Visual comparison dashboard
```

## Project Structure

```
spatial-llm/
├── scripts/
│   └── spatial_bench.py           # Spatial reasoning benchmark
├── training/
│   ├── generate_data.py           # Memorization training data generator
│   ├── train.py                   # QLoRA fine-tuning script
│   ├── merge_and_convert.py       # LoRA merge + GGUF conversion
│   └── data/                      # Training JSONL files
├── models/
│   ├── Modelfile.lfm25            # Ollama Modelfile for fine-tuned model
│   └── ollama_library.json        # Model registry data
├── results/spatial/               # Benchmark result JSONs
├── docs/
│   ├── index.html                 # Interactive comparison dashboard
│   └── comparison_data.json       # Dashboard data
├── CLAUDE.md                      # Project instructions
├── ROADMAP.md                     # Phase-by-phase plan
└── requirements.txt               # Python dependencies
```

## Training Approach

**Memorization pattern**: instead of diverse reasoning variants, each letter gets 20 identical examples mapping letter -> exact coordinates. The model learns a direct lookup table.

| Parameter | Value |
|-----------|-------|
| Base model | LFM2.5-Thinking:1.2B |
| Method | QLoRA (4-bit NF4) |
| LoRA rank | 32 |
| LoRA alpha | 64 |
| Learning rate | 2e-4 |
| Epochs | 30 |
| Examples | 520 (26 letters x 20 repeats) |
| Final train loss | 0.005 |
| Final train accuracy | 99.84% |

## Roadmap

- [x] Spatial benchmark design (7x7 grid, 26 letters)
- [x] Pre-training baselines (LFM2.5, Qwen3, DeepSeek-R1)
- [x] Model selection (LFM2.5 — zero loops, reliable thinking)
- [x] Memorization fine-tuning (avg IoU 0.139 -> 0.590)
- [x] Visual comparison dashboard
- [ ] MCP tool-augmented reasoning
- [ ] Fill experiment matrix: {no tools, with tools} x {no training, fine-tuned}

## License

This project is licensed under the [MIT License](LICENSE).

## Author

**Adityo Nugroho** ([@adityonugrohoid](https://github.com/adityonugrohoid))
