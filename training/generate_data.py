"""Generate spatial training data with memorization pattern.

Each letter gets many repeated examples with the same exact coordinates.
The model learns a direct lookup: letter → coordinates. Minimal thinking,
maximum repetition of the correct answer.

Usage:
    python training/generate_data.py
    python training/generate_data.py --repeats 20
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from spatial_bench import LETTERS, GRID_SIZE, build_system_prompt, render_template

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "training" / "data"

ALL_LETTERS = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")


def make_thinking(letter: str, coords: set[tuple[int, int]]) -> str:
    """Minimal, consistent thinking block — just the grid verification."""
    sorted_coords = sorted(coords, key=lambda c: (-c[1], c[0]))

    # Group by row
    rows: dict[int, list[int]] = {}
    for x, y in sorted_coords:
        rows.setdefault(y, []).append(x)
    for y in rows:
        rows[y].sort()

    lines = [
        f'Let me visualize the capital letter "{letter}" on the 7x7 grid.',
    ]
    lines.append("")
    lines.append("I'll build it row by row, from top (y=6) to bottom (y=0):")
    lines.append("")

    for y in range(GRID_SIZE - 1, -1, -1):
        if y in rows:
            xs = rows[y]
            row_display = " ".join("#" if x in xs else "." for x in range(GRID_SIZE))
            coord_list = ", ".join(f"({x}, {y})" for x in xs)
            lines.append(f"Row y={y}: {row_display}  -> {coord_list}")
        else:
            lines.append(f"Row y={y}: . . . . . . .  -> (empty)")

    lines.append("")
    lines.append(
        f"That gives me {len(coords)} blocks total. Let me verify by scanning the grid:"
    )

    grid = render_template(coords)
    lines.append(grid)
    lines.append("")
    lines.append(f'The letter "{letter}" is correctly formed and centered.')

    return "\n".join(lines)


def make_example(letter: str) -> dict:
    """Create one training example: system + user + assistant with exact coordinates."""
    coords = LETTERS[letter]
    system_prompt = build_system_prompt(letter)
    ordered = sorted(coords, key=lambda c: (-c[1], c[0]))

    thinking = make_thinking(letter, coords)
    coord_lines = "\n".join(f"({x}, {y})" for x, y in ordered)
    assistant_content = f"<think>\n{thinking}\n</think>\n\nDESIGN\n{coord_lines}\nEND"

    return {
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": "Design the letter."},
            {"role": "assistant", "content": assistant_content},
        ]
    }


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Generate memorization training data")
    parser.add_argument(
        "--repeats",
        type=int,
        default=20,
        help="Number of repeated examples per letter (default: 20)",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Generate repeated examples — same content per letter, repeated N times
    train_data = []
    for letter in ALL_LETTERS:
        example = make_example(letter)
        for _ in range(args.repeats):
            train_data.append(example)

    random.shuffle(train_data)

    # No eval split — memorization doesn't need generalization testing
    train_path = OUT_DIR / "spatial_train.jsonl"
    with open(train_path, "w") as f:
        for example in train_data:
            f.write(json.dumps(example) + "\n")

    print(f"Generated {len(train_data)} examples ({len(ALL_LETTERS)} letters x {args.repeats} repeats)")
    print(f"Saved: {train_path}")
    print()

    # Show one example
    sample = make_example("T")
    print("Sample (letter T):")
    print("-" * 60)
    print(sample["messages"][2]["content"])
    print("-" * 60)


if __name__ == "__main__":
    main()
