"""Generate spatial reasoning training data for QLoRA fine-tuning.

Produces chat-completion JSONL teaching LFM2.5-Thinking:1.2B to output
letter shapes on a 7x7 grid. Includes <think> blocks with chain-of-thought
reasoning so the model learns spatial reasoning, not just memorization.

All 26 letters used for training (with multiple reasoning variants).
Eval split uses a held-out reasoning variant per letter.

Each training example includes:
  1. System prompt (same as benchmark)
  2. User message ("Design the letter.")
  3. Assistant response with <think> reasoning + DESIGN/END coordinates

Usage:
    python training/generate_data.py
    python training/generate_data.py --variants 6
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

# Import LETTERS from the benchmark
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from spatial_bench import LETTERS, GRID_SIZE, build_system_prompt, render_template

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "training" / "data"

ALL_LETTERS = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")


# ---------------------------------------------------------------------------
# Chain-of-thought reasoning templates
# ---------------------------------------------------------------------------

def describe_letter_shape(letter: str) -> str:
    """Return a human-readable description of the letter's visual structure."""
    descriptions: dict[str, str] = {
        "A": "The letter A has a pointed top, two diagonal sides sloping down, and a horizontal crossbar in the middle.",
        "B": "The letter B has a vertical stroke on the left, with two bumps on the right — one upper and one lower, connected by a horizontal bar in the middle.",
        "C": "The letter C is an open curve — a horizontal bar on top, a vertical stroke going down the left side, and a horizontal bar on the bottom. The right side is open.",
        "D": "The letter D has a vertical stroke on the left and a curved right side, forming a half-circle shape. Horizontal bars connect at the top and bottom.",
        "E": "The letter E has a vertical stroke on the left with three horizontal bars extending right: one at the top, one in the middle, and one at the bottom.",
        "F": "The letter F is like E but without the bottom bar. It has a vertical stroke on the left, a horizontal bar at the top, and a shorter horizontal bar in the middle.",
        "G": "The letter G is like C with an added horizontal bar poking inward from the right side at the middle. Open curve with a shelf.",
        "H": "The letter H has two vertical strokes on the left and right, connected by a horizontal crossbar in the middle.",
        "I": "The letter I has a horizontal bar at the top, a horizontal bar at the bottom, and a vertical stroke connecting them through the center.",
        "J": "The letter J has a horizontal bar at the top, a vertical stroke dropping down from the right side, and a hook curving left at the bottom.",
        "K": "The letter K has a vertical stroke on the left. From the middle, two diagonal lines extend right — one going up-right to the top, one going down-right to the bottom.",
        "L": "The letter L is simple: a vertical stroke going down the left side, with a horizontal bar extending right along the bottom.",
        "M": "The letter M has two vertical strokes on the left and right, with two diagonal strokes meeting at a center point, forming a W-shape at the top.",
        "N": "The letter N has two vertical strokes on the left and right, with a diagonal stroke going from the top-left down to the bottom-right.",
        "O": "The letter O is a rounded rectangle: horizontal bars on top and bottom, vertical strokes on left and right sides.",
        "P": "The letter P has a vertical stroke on the left with a bump on the upper right — a horizontal bar at the top, a curve right, and a horizontal bar returning at the middle.",
        "Q": "The letter Q is like O but with a small tail extending from the bottom-right corner downward.",
        "R": "The letter R is like P (vertical stroke + upper bump) but with an added diagonal leg extending from the middle down to the bottom-right.",
        "S": "The letter S has two curves: the top curves right from a horizontal bar, the bottom curves left, connected by a diagonal in the middle.",
        "T": "The letter T has a horizontal bar spanning the full width at the top, and a single vertical stroke dropping straight down from the center.",
        "U": "The letter U has two vertical strokes on the left and right, connected by a horizontal bar at the bottom. The top is open.",
        "V": "The letter V has two diagonal strokes meeting at a point at the bottom center, spreading outward to the top-left and top-right.",
        "W": "The letter W has two vertical strokes on the outer edges, with two V-shapes meeting at points, creating a zigzag pattern at the bottom.",
        "X": "The letter X has two diagonal strokes crossing at the center — one from top-left to bottom-right, one from top-right to bottom-left.",
        "Y": "The letter Y has two diagonal strokes meeting at the center, then a single vertical stroke dropping straight down from that center point.",
        "Z": "The letter Z has a horizontal bar at the top, a diagonal stroke going from top-right down to bottom-left, and a horizontal bar at the bottom.",
    }
    return descriptions.get(letter, f"The letter {letter}.")


def group_coords_by_structure(letter: str, coords: set[tuple[int, int]]) -> list[tuple[str, list[tuple[int, int]]]]:
    """Group coordinates into structural parts (bars, strokes, diagonals) for reasoning."""
    sorted_coords = sorted(coords, key=lambda c: (-c[1], c[0]))  # top-to-bottom, left-to-right

    # Group by rows (horizontal segments)
    rows: dict[int, list[int]] = {}
    for x, y in sorted_coords:
        rows.setdefault(y, []).append(x)
    for y in rows:
        rows[y].sort()

    # Group by columns (vertical segments)
    cols: dict[int, list[int]] = {}
    for x, y in sorted_coords:
        cols.setdefault(x, []).append(y)
    for x in cols:
        cols[x].sort()

    parts: list[tuple[str, list[tuple[int, int]]]] = []

    # Find horizontal bars (3+ consecutive x values in same row)
    used: set[tuple[int, int]] = set()
    for y in sorted(rows.keys(), reverse=True):
        xs = rows[y]
        if len(xs) >= 3:
            # Check if consecutive
            runs = _find_runs(xs)
            for run in runs:
                if len(run) >= 3:
                    bar_coords = [(x, y) for x in run]
                    parts.append((f"horizontal bar at y={y} from x={run[0]} to x={run[-1]}", bar_coords))
                    used.update(bar_coords)

    # Find vertical strokes (3+ consecutive y values in same column)
    for x in sorted(cols.keys()):
        ys = [y for y in cols[x] if (x, y) not in used]
        if len(ys) >= 2:
            runs = _find_runs(ys)
            for run in runs:
                if len(run) >= 2:
                    stroke_coords = [(x, y) for y in run]
                    parts.append((f"vertical stroke at x={x} from y={min(run)} to y={max(run)}", stroke_coords))
                    used.update(stroke_coords)

    # Remaining individual blocks
    remaining = [(x, y) for x, y in sorted_coords if (x, y) not in used]
    if remaining:
        for x, y in remaining:
            parts.append((f"block at ({x}, {y})", [(x, y)]))

    return parts


def _find_runs(values: list[int]) -> list[list[int]]:
    """Find consecutive runs in a sorted list of integers."""
    if not values:
        return []
    runs: list[list[int]] = [[values[0]]]
    for v in values[1:]:
        if v == runs[-1][-1] + 1:
            runs[-1].append(v)
        else:
            runs.append([v])
    return runs


def generate_thinking(letter: str, coords: set[tuple[int, int]], variant: int = 0) -> str:
    """Generate a chain-of-thought reasoning block for a letter design."""
    shape_desc = describe_letter_shape(letter)
    parts = group_coords_by_structure(letter, coords)
    grid_text = render_template(coords)

    generators = [
        _thinking_structured,
        _thinking_visual,
        _thinking_analytical,
        _thinking_brief,
        _thinking_grid_check,
        _thinking_bottom_up,
        _thinking_column_scan,
        _thinking_part_count,
        _thinking_symmetry,
        _thinking_coordinate_list,
    ]
    idx = variant % len(generators)
    return generators[idx](letter, shape_desc, parts, coords, grid_text)


def _thinking_structured(
    letter: str,
    shape_desc: str,
    parts: list[tuple[str, list[tuple[int, int]]]],
    coords: set[tuple[int, int]],
    grid_text: str,
) -> str:
    """Structured step-by-step reasoning."""
    lines = [
        f"I need to design the capital letter \"{letter}\" on a 7x7 grid.",
        f"",
        f"First, let me think about what {letter} looks like:",
        f"{shape_desc}",
        f"",
        f"Now let me plan the blocks, working from top to bottom:",
        f"",
    ]

    for desc, part_coords in parts:
        lines.append(f"- {desc.capitalize()}: {', '.join(f'({x}, {y})' for x, y in part_coords)}")

    lines.extend([
        f"",
        f"Total: {len(coords)} blocks.",
        f"",
        f"Let me verify by visualizing the grid:",
        grid_text,
        f"",
        f"That looks like a proper {letter}. The letter is centered on the grid.",
    ])

    return "\n".join(lines)


def _thinking_visual(
    letter: str,
    shape_desc: str,
    parts: list[tuple[str, list[tuple[int, int]]]],
    coords: set[tuple[int, int]],
    grid_text: str,
) -> str:
    """Visual/spatial reasoning approach."""
    sorted_coords = sorted(coords, key=lambda c: (-c[1], c[0]))

    # Group by row for row-by-row description
    rows: dict[int, list[int]] = {}
    for x, y in sorted_coords:
        rows.setdefault(y, []).append(x)
    for y in rows:
        rows[y].sort()

    lines = [
        f"Let me visualize the capital letter \"{letter}\" on the 7x7 grid.",
        f"{shape_desc}",
        f"",
        f"I'll build it row by row, from top (y=6) to bottom (y=0):",
        f"",
    ]

    for y in range(GRID_SIZE - 1, -1, -1):
        if y in rows:
            xs = rows[y]
            row_display = " ".join("#" if x in xs else "." for x in range(GRID_SIZE))
            coord_list = ", ".join(f"({x}, {y})" for x in xs)
            lines.append(f"Row y={y}: {row_display}  -> {coord_list}")
        else:
            lines.append(f"Row y={y}: . . . . . . .  -> (empty)")

    lines.extend([
        f"",
        f"That gives me {len(coords)} blocks total. The shape is centered and looks correct.",
    ])

    return "\n".join(lines)


def _thinking_analytical(
    letter: str,
    shape_desc: str,
    parts: list[tuple[str, list[tuple[int, int]]]],
    coords: set[tuple[int, int]],
    grid_text: str,
) -> str:
    """Analytical reasoning — decompose into strokes then list coordinates."""
    lines = [
        f"The capital letter \"{letter}\" — let me break it into strokes.",
        f"{shape_desc}",
        f"",
        f"On a 7x7 grid (x: 0-6, y: 0-6, origin bottom-left), I need to center it.",
        f"The grid center is around x=3, y=3.",
        f"",
        f"Decomposing into parts:",
    ]

    for i, (desc, part_coords) in enumerate(parts, 1):
        lines.append(f"  Part {i}: {desc}")
        for x, y in part_coords:
            lines.append(f"    ({x}, {y})")

    lines.extend([
        f"",
        f"Collecting all unique coordinates: {len(coords)} blocks.",
        f"",
        f"Verification:",
        grid_text,
        f"",
        f"The letter \"{letter}\" is correctly formed and centered.",
    ])

    return "\n".join(lines)


def _thinking_brief(
    letter: str,
    shape_desc: str,
    parts: list[tuple[str, list[tuple[int, int]]]],
    coords: set[tuple[int, int]],
    grid_text: str,
) -> str:
    """Brief, concise reasoning — minimal text, focus on coordinates."""
    sorted_coords = sorted(coords, key=lambda c: (-c[1], c[0]))
    lines = [
        f"Capital \"{letter}\" on 7x7 grid, centered.",
        f"{shape_desc}",
        f"",
        f"Coordinates ({len(coords)} blocks):",
    ]

    for desc, part_coords in parts:
        coord_str = ", ".join(f"({x},{y})" for x, y in part_coords)
        lines.append(f"  {desc}: {coord_str}")

    lines.extend([
        f"",
        f"Verified — {len(coords)} blocks, correctly centered.",
    ])

    return "\n".join(lines)


def _thinking_grid_check(
    letter: str,
    shape_desc: str,
    parts: list[tuple[str, list[tuple[int, int]]]],
    coords: set[tuple[int, int]],
    grid_text: str,
) -> str:
    """Grid-first reasoning — start with the visual grid, then extract coordinates."""
    sorted_coords = sorted(coords, key=lambda c: (-c[1], c[0]))

    # Group by row
    rows: dict[int, list[int]] = {}
    for x, y in sorted_coords:
        rows.setdefault(y, []).append(x)
    for y in rows:
        rows[y].sort()

    lines = [
        f"I need to place the capital letter \"{letter}\" on a 7x7 grid.",
        f"{shape_desc}",
        f"",
        f"Let me first draw the target grid:",
        grid_text,
        f"",
        f"Now I'll read off the coordinates from the grid, row by row:",
        f"",
    ]

    for y in range(GRID_SIZE - 1, -1, -1):
        if y in rows:
            xs = rows[y]
            coord_list = ", ".join(f"({x}, {y})" for x in xs)
            lines.append(f"  y={y}: {coord_list}")

    lines.extend([
        f"",
        f"That's {len(coords)} blocks total. The \"{letter}\" shape looks correct.",
    ])

    return "\n".join(lines)


def _thinking_bottom_up(
    letter: str,
    shape_desc: str,
    parts: list[tuple[str, list[tuple[int, int]]]],
    coords: set[tuple[int, int]],
    grid_text: str,
) -> str:
    """Bottom-up reasoning — build letter from bottom to top."""
    sorted_coords = sorted(coords, key=lambda c: (c[1], c[0]))  # bottom-to-top

    # Group by row
    rows: dict[int, list[int]] = {}
    for x, y in sorted_coords:
        rows.setdefault(y, []).append(x)
    for y in rows:
        rows[y].sort()

    lines = [
        f"Building the capital letter \"{letter}\" from the bottom up on a 7x7 grid.",
        f"{shape_desc}",
        f"",
        f"Starting from y=0 (bottom) to y=6 (top):",
        f"",
    ]

    for y in range(GRID_SIZE):
        if y in rows:
            xs = rows[y]
            coord_list = ", ".join(f"({x}, {y})" for x in xs)
            lines.append(f"  Row y={y}: place blocks at {coord_list}")
        else:
            lines.append(f"  Row y={y}: empty")

    lines.extend([
        f"",
        f"Total: {len(coords)} blocks.",
        f"",
        f"Verification grid:",
        grid_text,
        f"",
        f"The letter \"{letter}\" is complete and centered on the grid.",
    ])

    return "\n".join(lines)


def _thinking_column_scan(
    letter: str,
    shape_desc: str,
    parts: list[tuple[str, list[tuple[int, int]]]],
    coords: set[tuple[int, int]],
    grid_text: str,
) -> str:
    """Column-by-column scan — build letter left to right."""
    sorted_coords = sorted(coords, key=lambda c: (c[0], c[1]))

    # Group by column
    cols: dict[int, list[int]] = {}
    for x, y in sorted_coords:
        cols.setdefault(x, []).append(y)
    for x in cols:
        cols[x].sort()

    lines = [
        f"Designing the capital letter \"{letter}\" column by column on a 7x7 grid.",
        f"{shape_desc}",
        f"",
        f"Scanning from left (x=0) to right (x=6):",
        f"",
    ]

    for x in range(GRID_SIZE):
        if x in cols:
            ys = cols[x]
            coord_list = ", ".join(f"({x}, {y})" for y in ys)
            lines.append(f"  Column x={x}: blocks at {coord_list}")
        else:
            lines.append(f"  Column x={x}: empty")

    lines.extend([
        f"",
        f"Total: {len(coords)} blocks.",
        grid_text,
        f"",
        f"The \"{letter}\" is correctly shaped and centered.",
    ])

    return "\n".join(lines)


def _thinking_part_count(
    letter: str,
    shape_desc: str,
    parts: list[tuple[str, list[tuple[int, int]]]],
    coords: set[tuple[int, int]],
    grid_text: str,
) -> str:
    """Part-counting approach — enumerate parts with counts."""
    lines = [
        f"I need to design \"{letter}\" on the 7x7 grid.",
        f"{shape_desc}",
        f"",
        f"Breaking it down into {len(parts)} structural parts:",
        f"",
    ]

    running_total = 0
    for i, (desc, part_coords) in enumerate(parts, 1):
        count = len(part_coords)
        running_total += count
        coord_str = ", ".join(f"({x}, {y})" for x, y in part_coords)
        lines.append(f"  {i}. {desc} ({count} blocks): {coord_str}")

    lines.extend([
        f"",
        f"Running total: {running_total} blocks (should be {len(coords)}).",
        f"",
        grid_text,
        f"",
        f"Looks correct — the letter \"{letter}\" is properly centered on the grid.",
    ])

    return "\n".join(lines)


def _thinking_symmetry(
    letter: str,
    shape_desc: str,
    parts: list[tuple[str, list[tuple[int, int]]]],
    coords: set[tuple[int, int]],
    grid_text: str,
) -> str:
    """Symmetry-based reasoning — note symmetry properties."""
    sorted_coords = sorted(coords, key=lambda c: (-c[1], c[0]))

    # Check x-axis symmetry (around x=3)
    mirrored = {(6 - x, y) for x, y in coords}
    x_symmetric = coords == mirrored

    lines = [
        f"Capital letter \"{letter}\" on a 7x7 grid, centered.",
        f"{shape_desc}",
        f"",
    ]

    if x_symmetric:
        lines.append(f"This letter is horizontally symmetric around x=3.")
    else:
        lines.append(f"This letter is not perfectly symmetric — need to be precise with coordinates.")

    lines.extend([
        f"",
        f"All {len(coords)} block coordinates:",
    ])

    for x, y in sorted_coords:
        lines.append(f"  ({x}, {y})")

    lines.extend([
        f"",
        f"Verification:",
        grid_text,
        f"",
        f"The letter \"{letter}\" is correctly formed.",
    ])

    return "\n".join(lines)


def _thinking_coordinate_list(
    letter: str,
    shape_desc: str,
    parts: list[tuple[str, list[tuple[int, int]]]],
    coords: set[tuple[int, int]],
    grid_text: str,
) -> str:
    """Direct coordinate listing — minimal reasoning, just enumerate."""
    sorted_coords = sorted(coords, key=lambda c: (-c[1], c[0]))

    lines = [
        f"The letter \"{letter}\" — {shape_desc}",
        f"",
        f"On the 7x7 grid, this needs {len(coords)} blocks at these positions:",
        f"",
    ]

    # Group by row
    rows: dict[int, list[int]] = {}
    for x, y in sorted_coords:
        rows.setdefault(y, []).append(x)
    for y in rows:
        rows[y].sort()

    for y in sorted(rows.keys(), reverse=True):
        xs = rows[y]
        coord_list = " ".join(f"({x},{y})" for x in xs)
        lines.append(f"  y={y}: {coord_list}")

    lines.extend([
        f"",
        grid_text,
        f"",
        f"Correct — {len(coords)} blocks, centered on the grid.",
    ])

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Training example generation
# ---------------------------------------------------------------------------


def make_example(letter: str, variant: int = 0) -> dict:
    """Create a single training example as a chat completion message list.

    Variant controls reasoning style:
      0 = structured (decompose into parts)
      1 = visual (row-by-row scan)
      2 = analytical (stroke decomposition)
      3 = brief (concise)
      4 = grid-check (grid-first, then extract coords)
      5 = bottom-up (build from bottom to top)
      6 = column-scan (left to right)
      7 = part-count (enumerate with running total)
      8 = symmetry (note symmetry properties)
      9 = coordinate-list (direct enumeration)
    """
    coords = LETTERS[letter]
    system_prompt = build_system_prompt(letter)

    # Always output coordinates top-to-bottom, left-to-right (canonical)
    ordered = sorted(coords, key=lambda c: (-c[1], c[0]))

    # Generate chain-of-thought reasoning
    thinking = generate_thinking(letter, coords, variant)

    coord_lines = "\n".join(f"({x}, {y})" for x, y in ordered)
    assistant_content = f"<think>\n{thinking}\n</think>\n\nDESIGN\n{coord_lines}\nEND"

    return {
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": "Design the letter."},
            {"role": "assistant", "content": assistant_content},
        ]
    }


def generate_dataset(letters: list[str], variants: int = 10) -> list[dict]:
    """Generate training examples for a set of letters with variants."""
    examples = []
    for letter in letters:
        for variant in range(variants):
            examples.append(make_example(letter, variant))
    return examples


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Generate spatial reasoning training data")
    parser.add_argument(
        "--variants", type=int, default=10,
        help="Number of reasoning variants per letter (default: 10)"
    )
    parser.add_argument(
        "--eval-variant", type=int, default=4,
        help="Which variant index to hold out for eval (default: 4 = grid-check)"
    )
    parser.add_argument(
        "--eval-variant-2", type=int, default=8,
        help="Second variant index to hold out for eval (default: 8 = symmetry)"
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed (default: 42)"
    )
    args = parser.parse_args()

    random.seed(args.seed)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Generate all examples for all 26 letters
    all_examples = generate_dataset(ALL_LETTERS, args.variants)

    # Split: hold out two variants per letter for eval
    eval_variants = {args.eval_variant, args.eval_variant_2}
    train_data = []
    eval_data = []
    for i, example in enumerate(all_examples):
        variant_idx = i % args.variants
        if variant_idx in eval_variants:
            eval_data.append(example)
        else:
            train_data.append(example)

    random.shuffle(train_data)

    # Save train split
    train_path = OUT_DIR / "spatial_train.jsonl"
    with open(train_path, "w") as f:
        for example in train_data:
            f.write(json.dumps(example) + "\n")

    # Save eval split
    eval_path = OUT_DIR / "spatial_eval.jsonl"
    with open(eval_path, "w") as f:
        for example in eval_data:
            f.write(json.dumps(example) + "\n")

    # Stats
    print(f"Total: {len(all_examples)} examples ({len(ALL_LETTERS)} letters x {args.variants} variants)")
    print(f"Train: {len(train_data)} examples")
    print(f"  Saved: {train_path}")
    print(f"Eval:  {len(eval_data)} examples (variant {args.eval_variant} held out)")
    print(f"  Saved: {eval_path}")
    print()

    # Show one example
    sample = train_data[0]
    letter = sample["messages"][0]["content"].split('"')[1]
    print(f"Sample (letter {letter}):")
    print("-" * 60)
    print(sample["messages"][2]["content"])
    print("-" * 60)


if __name__ == "__main__":
    main()
