"""Spatial reasoning benchmark: design letters on a 7x7 grid (Ollama edition).

Tests LLM ability to recall letter shapes and translate them to grid coordinates.
Design-only mode: single API call, model outputs coordinate list.

Supports both Ollama local and Ollama Cloud via the OpenAI-compatible endpoint.
Same prompt, same scoring, same format as nim-explorer — just different provider.

No token limits, no timeouts — every model gets unlimited time and tokens.

Usage:
    # Ollama local (default)
    python scripts/spatial_bench.py llama3.2:1b --letters T

    # Ollama Cloud
    python scripts/spatial_bench.py ministral-3:3b --letters T --api cloud

    # All 3 candidate models locally
    python scripts/spatial_bench.py --batch --letters T

    # Show reference to model (cheat mode, for debugging)
    python scripts/spatial_bench.py llama3.2:1b --letters T --reference
"""

from __future__ import annotations

import asyncio
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
from dotenv import load_dotenv
from rich.console import Console
from rich.table import Table

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

GRID_SIZE = 7

# Ollama endpoints (OpenAI-compatible for both local and cloud)
LOCAL_URL = os.getenv("OLLAMA_LOCAL_HOST", "http://localhost:11434")
CLOUD_URL = os.getenv("OLLAMA_CLOUD_HOST", "https://ollama.com")
CLOUD_KEY = os.getenv("OLLAMA_API_KEY", "")

# Our 3 candidate models for batch mode
CANDIDATE_MODELS = ["gemma3:1b", "llama3.2:1b", "ministral-3:3b"]

console = Console(width=120)

# ---------------------------------------------------------------------------
# Reference letter templates (7x7 grid, y=0 bottom, y=6 top)
# ---------------------------------------------------------------------------

LETTERS: dict[str, set[tuple[int, int]]] = {
    "A": {
        (3, 6),
        (2, 5), (4, 5),
        (1, 4), (5, 4),
        (1, 3), (2, 3), (3, 3), (4, 3), (5, 3),
        (1, 2), (5, 2),
        (1, 1), (5, 1),
    },
    "B": {
        (1, 6), (2, 6), (3, 6), (4, 6),
        (1, 5), (5, 5),
        (1, 4), (2, 4), (3, 4), (4, 4),
        (1, 3), (5, 3),
        (1, 2), (5, 2),
        (1, 1), (2, 1), (3, 1), (4, 1),
    },
    "C": {
        (1, 6), (2, 6), (3, 6), (4, 6), (5, 6),
        (1, 5), (1, 4), (1, 3), (1, 2),
        (1, 1), (2, 1), (3, 1), (4, 1), (5, 1),
    },
    "D": {
        (1, 6), (2, 6), (3, 6), (4, 6),
        (1, 5), (5, 5),
        (1, 4), (5, 4),
        (1, 3), (5, 3),
        (1, 2), (5, 2),
        (1, 1), (2, 1), (3, 1), (4, 1),
    },
    "E": {
        (1, 6), (2, 6), (3, 6), (4, 6), (5, 6),
        (1, 5),
        (1, 4), (2, 4), (3, 4), (4, 4),
        (1, 3),
        (1, 2),
        (1, 1), (2, 1), (3, 1), (4, 1), (5, 1),
    },
    "F": {
        (1, 6), (2, 6), (3, 6), (4, 6), (5, 6),
        (1, 5),
        (1, 4), (2, 4), (3, 4), (4, 4),
        (1, 3), (1, 2), (1, 1),
    },
    "G": {
        (1, 6), (2, 6), (3, 6), (4, 6), (5, 6),
        (1, 5), (1, 4), (1, 3),
        (1, 2), (3, 3), (4, 3), (5, 3),
        (5, 2),
        (1, 1), (2, 1), (3, 1), (4, 1), (5, 1),
    },
    "H": {
        (1, 6), (5, 6),
        (1, 5), (5, 5),
        (1, 4), (5, 4),
        (1, 3), (2, 3), (3, 3), (4, 3), (5, 3),
        (1, 2), (5, 2),
        (1, 1), (5, 1),
    },
    "I": {
        (1, 6), (2, 6), (3, 6), (4, 6), (5, 6),
        (3, 5), (3, 4), (3, 3), (3, 2),
        (1, 1), (2, 1), (3, 1), (4, 1), (5, 1),
    },
    "J": {
        (1, 6), (2, 6), (3, 6), (4, 6), (5, 6),
        (4, 5), (4, 4), (4, 3), (4, 2),
        (1, 1), (2, 1), (3, 1),
        (1, 2),
    },
    "K": {
        (1, 6), (5, 6),
        (1, 5), (4, 5),
        (1, 4), (3, 4),
        (1, 3), (2, 3),
        (1, 2), (3, 2),
        (1, 1), (4, 1),
    },
    "L": {
        (1, 6), (1, 5), (1, 4), (1, 3), (1, 2),
        (1, 1), (2, 1), (3, 1), (4, 1), (5, 1),
    },
    "M": {
        (1, 6), (5, 6),
        (1, 5), (2, 5), (4, 5), (5, 5),
        (1, 4), (3, 4), (5, 4),
        (1, 3), (5, 3),
        (1, 2), (5, 2),
        (1, 1), (5, 1),
    },
    "N": {
        (1, 6), (5, 6),
        (1, 5), (2, 5), (5, 5),
        (1, 4), (3, 4), (5, 4),
        (1, 3), (4, 3), (5, 3),
        (1, 2), (5, 2),
        (1, 1), (5, 1),
    },
    "O": {
        (2, 6), (3, 6), (4, 6),
        (1, 5), (5, 5),
        (1, 4), (5, 4),
        (1, 3), (5, 3),
        (1, 2), (5, 2),
        (2, 1), (3, 1), (4, 1),
    },
    "P": {
        (1, 6), (2, 6), (3, 6), (4, 6),
        (1, 5), (5, 5),
        (1, 4), (2, 4), (3, 4), (4, 4),
        (1, 3), (1, 2), (1, 1),
    },
    "Q": {
        (2, 6), (3, 6), (4, 6),
        (1, 5), (5, 5),
        (1, 4), (5, 4),
        (1, 3), (4, 3), (5, 3),
        (1, 2), (5, 2),
        (2, 1), (3, 1), (4, 1),
        (5, 0),
    },
    "R": {
        (1, 6), (2, 6), (3, 6), (4, 6),
        (1, 5), (5, 5),
        (1, 4), (2, 4), (3, 4), (4, 4),
        (1, 3), (3, 3),
        (1, 2), (4, 2),
        (1, 1), (5, 1),
    },
    "S": {
        (2, 6), (3, 6), (4, 6), (5, 6),
        (1, 5),
        (2, 4), (3, 4), (4, 4),
        (5, 3),
        (5, 2),
        (1, 1), (2, 1), (3, 1), (4, 1),
    },
    "T": {
        (1, 6), (2, 6), (3, 6), (4, 6), (5, 6),
        (3, 5), (3, 4), (3, 3), (3, 2), (3, 1),
    },
    "U": {
        (1, 6), (5, 6),
        (1, 5), (5, 5),
        (1, 4), (5, 4),
        (1, 3), (5, 3),
        (1, 2), (5, 2),
        (2, 1), (3, 1), (4, 1),
    },
    "V": {
        (1, 6), (5, 6),
        (1, 5), (5, 5),
        (2, 4), (4, 4),
        (2, 3), (4, 3),
        (3, 2),
        (3, 1),
    },
    "W": {
        (1, 6), (5, 6),
        (1, 5), (5, 5),
        (1, 4), (3, 4), (5, 4),
        (1, 3), (3, 3), (5, 3),
        (1, 2), (2, 2), (4, 2), (5, 2),
        (2, 1), (4, 1),
    },
    "X": {
        (1, 6), (5, 6),
        (2, 5), (4, 5),
        (3, 4),
        (3, 3),
        (2, 2), (4, 2),
        (1, 1), (5, 1),
    },
    "Y": {
        (1, 6), (5, 6),
        (2, 5), (4, 5),
        (3, 4),
        (3, 3), (3, 2), (3, 1),
    },
    "Z": {
        (1, 6), (2, 6), (3, 6), (4, 6), (5, 6),
        (4, 5),
        (3, 4),
        (2, 3),
        (1, 2),
        (1, 1), (2, 1), (3, 1), (4, 1), (5, 1),
    },
}


# ---------------------------------------------------------------------------
# Grid rendering
# ---------------------------------------------------------------------------


def render_template(blocks: set[tuple[int, int]], size: int = GRID_SIZE) -> str:
    lines = []
    for y in range(size - 1, -1, -1):
        cells = " ".join("#" if (x, y) in blocks else "." for x in range(size))
        lines.append(f"y={y}  {cells}")
    lines.append(f"      {' '.join(str(x) for x in range(size))}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------


def score(
    placed: set[tuple[int, int]], reference: set[tuple[int, int]]
) -> dict[str, Any]:
    intersection = placed & reference
    union = placed | reference
    iou = len(intersection) / len(union) if union else 0.0
    precision = len(intersection) / len(placed) if placed else 0.0
    recall = len(intersection) / len(reference) if reference else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall)
        else 0.0
    )
    return {
        "iou": round(iou, 3),
        "precision": round(precision, 3),
        "recall": round(recall, 3),
        "f1": round(f1, 3),
        "placed": len(placed),
        "reference": len(reference),
        "correct": len(intersection),
        "extra": len(placed - reference),
        "missing": len(reference - placed),
    }


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------


def build_system_prompt(letter: str, show_reference: bool = False) -> str:
    prompt = f'''You are designing the capital letter "{letter}" on a 7x7 grid using blocks.

Coordinate system:
- x = column (0-6, left to right)
- y = row (0-6, bottom to top)
- (0, 0) is the bottom-left corner, (6, 6) is the top-right corner

Center your letter on the grid.

Think about what the capital letter "{letter}" looks like, then plan all the blocks needed to form that shape.

Output your block layout as a list of (x, y) coordinates in this format:
DESIGN
(x1, y1)
(x2, y2)
...
END'''

    if show_reference:
        ref = render_template(LETTERS[letter])
        prompt += f"\n\nTarget shape:\n{ref}"

    return prompt


def parse_design(text: str) -> list[tuple[int, int]]:
    """Extract (x, y) coordinates from DESIGN/END block. Falls back to full text."""
    marker = re.search(r"DESIGN\s*\n(.*?)(?:END|$)", text, re.DOTALL)
    search_text = marker.group(1) if marker else text

    coords: list[tuple[int, int]] = []
    for m in re.finditer(r"\((\d+)\s*,\s*(\d+)\)", search_text):
        x, y = int(m.group(1)), int(m.group(2))
        if 0 <= x < GRID_SIZE and 0 <= y < GRID_SIZE:
            coords.append((x, y))
    return coords


# ---------------------------------------------------------------------------
# API — Ollama OpenAI-compatible endpoint
# ---------------------------------------------------------------------------


def get_api_config(api: str) -> tuple[str, dict[str, str]]:
    """Return (base_url, headers) for the given API target."""
    if api == "cloud":
        if not CLOUD_KEY:
            raise ValueError("OLLAMA_API_KEY required for cloud API. Set in .env")
        return CLOUD_URL, {
            "Authorization": f"Bearer {CLOUD_KEY}",
            "Content-Type": "application/json",
        }
    else:
        return LOCAL_URL, {
            "Content-Type": "application/json",
        }


async def chat(
    client: httpx.AsyncClient,
    model: str,
    messages: list[dict],
    base_url: str,
    headers: dict[str, str],
) -> dict[str, Any]:
    """Chat completion via OpenAI-compatible endpoint. No token limits."""
    try:
        resp = await client.post(
            f"{base_url}/v1/chat/completions",
            headers=headers,
            json={
                "model": model,
                "messages": messages,
                "temperature": 0.1,
            },
            timeout=None,
        )
    except httpx.ConnectError as exc:
        return {"http": 0, "body": {"error": f"Connection error: {exc}"}}
    except httpx.HTTPStatusError as exc:
        return {"http": exc.response.status_code, "body": {"error": str(exc)}}
    try:
        return {"http": resp.status_code, "body": resp.json()}
    except Exception:
        return {"http": resp.status_code, "body": resp.text[:500]}


def extract_content(result: dict[str, Any]) -> str:
    body = result.get("body", {})
    if not isinstance(body, dict):
        return ""
    choices = body.get("choices", [])
    if not choices:
        return ""
    return choices[0].get("message", {}).get("content", "") or ""


def extract_usage(result: dict[str, Any]) -> dict[str, int]:
    body = result.get("body", {})
    if not isinstance(body, dict):
        return {}
    return body.get("usage", {}) or {}


# ---------------------------------------------------------------------------
# CLI output helpers
# ---------------------------------------------------------------------------


def _dump_turn(
    con: Console,
    messages: list[dict],
    model: str,
    response_body: dict,
    choice: dict,
    usage: dict,
) -> None:
    con.rule("[bold]Design Request[/]", style="dim")

    con.print(f"  [bold cyan]REQUEST[/]")
    con.print(f"    [cyan]model:[/] {model}")
    con.print(f"    [cyan]temperature:[/] 0.1")
    con.print(f"    [cyan]messages:[/] {len(messages)} total")
    for i, msg in enumerate(messages):
        con.print(f"      [cyan]msg[{i}] role=[/]{msg['role']}")
        for line in msg["content"].splitlines():
            con.print(f"        [dim]{line}[/]")
    con.print()

    con.print(f"  [bold green]RESPONSE[/]")
    for k in ("id", "object", "created", "model", "system_fingerprint"):
        if k in response_body:
            con.print(f"    [green]{k}:[/] {response_body[k]!r}")
    con.print(f"    [bold yellow]choices[0]:[/]")
    for k, v in choice.items():
        if k == "message":
            con.print(f"      [yellow]message:[/]")
            for mk, mv in v.items():
                con.print(f"        [yellow]{mk}:[/] {mv!r}")
        else:
            con.print(f"      [yellow]{k}:[/] {v!r}")
    con.print(f"    [bold magenta]usage:[/]")
    for k, v in usage.items():
        con.print(f"      [magenta]{k}:[/] {v}")
    con.print()


# ---------------------------------------------------------------------------
# Benchmark: one model x one letter (design-only)
# ---------------------------------------------------------------------------


async def run_letter(
    model: str,
    letter: str,
    api: str = "local",
    show_reference: bool = False,
    verbose: bool = True,
) -> dict[str, Any]:
    if letter not in LETTERS:
        raise ValueError(f"Unknown letter '{letter}'. Available: {sorted(LETTERS)}")

    reference = LETTERS[letter]
    base_url, headers = get_api_config(api)

    system_prompt = build_system_prompt(letter, show_reference)
    design_prompt = "Design the letter."

    if verbose:
        console.rule(f"[bold cyan]{model} -> Letter {letter}[/] ({api})")
        console.print(f"Reference ({len(reference)} blocks):")
        console.print(render_template(reference))
        console.print()
        console.print(f"[bold]Endpoint:[/] {base_url}/v1/chat/completions")
        console.print()

    messages: list[dict] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": design_prompt},
    ]

    design_raw = ""
    design_coords: list[tuple[int, int]] = []
    response_body: dict = {}
    usage: dict = {}

    async with httpx.AsyncClient() as client:
        result = await chat(client, model, messages, base_url, headers)
        response_body = result.get("body", {})
        usage = extract_usage(result)

        choice = {}
        if isinstance(response_body, dict):
            choices = response_body.get("choices", [])
            if choices:
                choice = choices[0]

        if result["http"] != 200:
            if verbose:
                console.print(f"  [red]API error: HTTP {result['http']}: {response_body}[/]")
        else:
            design_raw = extract_content(result)
            design_coords = parse_design(design_raw)

            if verbose:
                _dump_turn(console, messages, model, response_body, choice, usage)

                console.print(f"  [bold blue]DESIGN PARSED[/]")
                console.print(f"    [blue]coordinates:[/] {len(design_coords)} blocks")
                for coord in design_coords:
                    console.print(f"      [blue]({coord[0]}, {coord[1]})[/]")
                console.print()

    # Score design against reference
    design_scores = score(set(design_coords), reference) if design_coords else {
        "iou": 0.0, "precision": 0.0, "recall": 0.0, "f1": 0.0,
        "placed": 0, "reference": len(reference), "correct": 0,
        "extra": 0, "missing": len(reference),
    }

    if verbose:
        console.print("[bold blue]Design grid (model's output):[/]")
        console.print(render_template(set(design_coords)))
        console.print()
        console.print("[bold]Reference:[/]")
        console.print(render_template(reference))
        console.print()

        table = Table(title="Score (design vs reference)")
        table.add_column("Metric")
        table.add_column("Value", justify="right")
        for k, v in design_scores.items():
            table.add_row(k, str(v))
        total_tokens = usage.get("total_tokens", "n/a")
        table.add_row("total_tokens", str(total_tokens))
        console.print(table)

    report = {
        "model": model,
        "letter": letter,
        "mode": "design",
        "api": api,
        "endpoint": f"{base_url}/v1/chat/completions",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "show_reference": show_reference,
        "system_prompt": system_prompt,
        "temperature": 0.1,
        "design_raw": design_raw,
        "design_coords": sorted(design_coords),
        "design_scores": design_scores,
        "usage": usage,
        "http_status": result["http"],
        "response": response_body,
    }

    return report


def save_report(report: dict[str, Any]) -> Path:
    out_dir = ROOT / "results" / "spatial"
    out_dir.mkdir(parents=True, exist_ok=True)
    safe = report["model"].replace("/", "--").replace(":", "-")
    path = out_dir / f"{safe}_{report['letter']}_{report['api']}.json"
    path.write_text(json.dumps(report, indent=2, default=str))
    return path


# ---------------------------------------------------------------------------
# Batch runner
# ---------------------------------------------------------------------------


async def run_batch(
    letters: list[str],
    api: str,
    show_reference: bool,
    models: list[str] | None = None,
) -> None:
    model_list = models or CANDIDATE_MODELS
    console.print(
        f"[bold]Batch: {len(model_list)} models x {len(letters)} letters"
        f" ({api}) = {len(model_list) * len(letters)} attempts[/]"
    )

    results: list[dict[str, Any]] = []

    for model in model_list:
        for letter in letters:
            safe = model.replace("/", "--").replace(":", "-")
            out = ROOT / "results" / "spatial" / f"{safe}_{letter}_{api}.json"
            if out.exists():
                console.print(f"  SKIP {model} {letter} (already exists)")
                continue

            try:
                report = await run_letter(model, letter, api, show_reference, verbose=True)
                path = save_report(report)
                console.print(f"  [bold]Saved:[/] {path}")
                results.append(report)
            except Exception as e:
                console.print(f"  [red]FAIL {model} {letter}: {e}[/]")

    # Summary table
    if results:
        console.print()
        table = Table(title=f"Batch Results — Letter(s) {','.join(letters)} ({api})")
        table.add_column("Model")
        table.add_column("Letter")
        table.add_column("IoU", justify="right")
        table.add_column("Precision", justify="right")
        table.add_column("Recall", justify="right")
        table.add_column("Blocks", justify="right")
        table.add_column("Tokens", justify="right")
        for r in results:
            ds = r["design_scores"]
            table.add_row(
                r["model"],
                r["letter"],
                str(ds["iou"]),
                str(ds["precision"]),
                str(ds["recall"]),
                f"{ds['placed']}/{ds['reference']}",
                str(r["usage"].get("total_tokens", "n/a")),
            )
        console.print(table)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(
        description="Spatial benchmark: design letters on a 7x7 grid (Ollama)"
    )
    parser.add_argument("model", nargs="?", help="Ollama model name (e.g. llama3.2:1b)")
    parser.add_argument(
        "--letters", default="T",
        help="Comma-separated letters (default: T)"
    )
    parser.add_argument(
        "--api", choices=["local", "cloud"], default="local",
        help="local = Ollama localhost, cloud = ollama.com (default: local)"
    )
    parser.add_argument(
        "--reference", action="store_true", help="Show reference template to model"
    )
    parser.add_argument(
        "--batch", action="store_true",
        help="Run all 3 candidate models (or --models list)"
    )
    parser.add_argument(
        "--models", default=None,
        help="Comma-separated model list for batch (overrides default candidates)"
    )
    args = parser.parse_args()

    letters = [l.strip().upper() for l in args.letters.split(",")]

    if args.batch:
        models = None
        if args.models:
            models = [m.strip() for m in args.models.split(",")]
        asyncio.run(run_batch(letters, args.api, args.reference, models))
    elif args.model:
        for letter in letters:
            report = asyncio.run(
                run_letter(args.model, letter, args.api, args.reference)
            )
            path = save_report(report)
            console.print(f"[bold]Saved:[/] {path}")
    else:
        parser.error("Provide a model name or --batch")


if __name__ == "__main__":
    main()
