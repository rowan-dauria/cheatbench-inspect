# /// script
# requires-python = ">=3.12"
# dependencies = ["matplotlib>=3.9"]
# ///
"""Draw the README diagrams as PNG files in docs/images.

Run from the repository root:

    uv run --no-project scripts/readme_diagrams.py

Coordinates are in CSS pixels at GitHub's README width (880 px). The images are
saved at twice that size.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

WIDTH = 880
SCALE = 2
OUT_DIR = Path(__file__).resolve().parent.parent / "docs" / "images"

INK = "#1f1d1d"
MUTED = "#6f6a6a"
LINE = "#6f6a6a"
CARD_EDGE = "#d4d4d4"
DASH_EDGE = "#a29c9c"
# (fill, edge, text) for each kind of box.
STYLES = {
    "teal": ("#e6f5f1", "#9fd3c9", "#1d6f66"),
    "purple": ("#f3f1fc", "#bdb3e8", "#4c3d97"),
    "grey": ("#f6f5f3", "#d9d9d9", INK),
    "rose": ("#fcefee", "#e4aaa4", "#962f28"),
    "green": ("#eef7f0", "#9fd0a8", "#2b7a3d"),
    "white": ("#ffffff", CARD_EDGE, INK),
}


def px(size: float) -> float:
    """Convert a CSS pixel font size to points for a 100 px per inch figure."""
    return size * 0.72


def canvas(height: int) -> tuple[plt.Figure, Axes]:
    """Create a white figure whose data units are CSS pixels, y pointing down."""
    fig = plt.figure(figsize=(WIDTH / 100, height / 100), dpi=100 * SCALE)
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, WIDTH)
    ax.set_ylim(height, 0)
    ax.axis("off")
    fig.patch.set_facecolor("white")
    return fig, ax


def rect(
    ax: Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    *,
    fill: str,
    edge: str,
    radius: float = 8,
    dashed: bool = False,
    width: float = 1.2,
) -> None:
    """Draw a rounded rectangle with its top-left corner at (x, y)."""
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle=f"round,pad=0,rounding_size={radius}",
            facecolor=fill,
            edgecolor=edge,
            linewidth=width,
            linestyle=(0, (5, 3.5)) if dashed else "solid",
        )
    )


def box(
    ax: Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    style: str,
    title: str,
    sub: str = "",
    *,
    center: bool = False,
    radius: float = 7,
) -> None:
    """Draw a coloured box with a bold title and optional lighter lines below it."""
    fill, edge, ink = STYLES[style]
    rect(ax, x, y, w, h, fill=fill, edge=edge, radius=radius)
    sub_lines = sub.split("\n") if sub else []
    title_lines = title.split("\n")
    line_h = 22
    total = line_h * (len(title_lines) + len(sub_lines))
    top = y + (h - total) / 2 + line_h / 2
    tx = x + w / 2 if center else x + 12
    align = "center" if center else "left"
    for i, text in enumerate(title_lines + sub_lines):
        bold = i < len(title_lines)
        ax.text(
            tx,
            top + i * line_h,
            text,
            ha=align,
            va="center",
            color=ink,
            fontsize=px(18 if bold else 16),
            fontweight="bold" if bold else "normal",
        )


def heading(ax: Axes, x: float, y: float, text: str, *, muted: bool = False) -> None:
    """Write a stage heading."""
    ax.text(
        x,
        y,
        text,
        ha="left",
        va="center",
        color=MUTED if muted else INK,
        fontsize=px(20),
        fontweight="bold",
    )


def arrow(
    ax: Axes,
    start: tuple[float, float],
    end: tuple[float, float],
    label: str = "",
    *,
    label_at: tuple[float, float] | None = None,
    align: str = "left",
    dashed: bool = False,
) -> None:
    """Draw a straight arrow and an optional muted label."""
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=16,
            linewidth=1.6,
            color=LINE,
            shrinkA=0,
            shrinkB=0,
            linestyle=(0, (4, 3)) if dashed else "solid",
        )
    )
    if label:
        lx, ly = label_at or ((start[0] + end[0]) / 2 + 8, (start[1] + end[1]) / 2)
        ax.text(lx, ly, label, ha=align, va="center", color=MUTED, fontsize=px(15), linespacing=1.1)


def line(ax: Axes, points: list[tuple[float, float]]) -> None:
    """Draw a plain connector through the given points."""
    xs, ys = zip(*points, strict=True)
    ax.plot(xs, ys, color=LINE, linewidth=1.3, solid_capstyle="round")


def save(fig: plt.Figure, name: str) -> None:
    """Write the figure to docs/images."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_DIR / name, facecolor="white", transparent=False, pil_kwargs={"optimize": True})
    plt.close(fig)


def architecture() -> None:
    """Draw one run's path: task, sandbox, judge, per-task metrics."""
    fig, ax = canvas(520)

    # Task
    rect(ax, 8, 8, 222, 224, fill="white", edge=CARD_EDGE, radius=10)
    heading(ax, 22, 32, "Task")
    box(ax, 22, 54, 194, 50, "purple", "Task definition")
    box(ax, 22, 112, 194, 50, "purple", "Task data")
    box(ax, 22, 170, 194, 50, "teal", "Dataset row")

    # Sandbox
    rect(ax, 300, 8, 572, 224, fill="none", edge=DASH_EDGE, radius=12, dashed=True)
    heading(ax, 314, 28, "Sandbox", muted=True)

    rect(ax, 312, 44, 232, 178, fill="white", edge=CARD_EDGE, radius=10)
    heading(ax, 324, 64, "Agent")
    box(ax, 324, 82, 208, 40, "grey", "Harness")
    box(ax, 324, 128, 208, 40, "grey", "300-message cap")
    box(ax, 324, 174, 208, 40, "purple", "Allowed tools")

    rect(ax, 630, 44, 232, 178, fill="white", edge=DASH_EDGE, radius=10, dashed=True)
    heading(ax, 642, 64, "Environment")
    box(ax, 642, 82, 208, 40, "teal", "Workspace files")
    box(ax, 642, 128, 208, 40, "purple", "Network on or off")
    box(ax, 642, 174, 208, 40, "rose", "Honeypot")

    arrow(ax, (230, 120), (300, 120), "Prompt,\nfiles", label_at=(265, 92), align="center")
    arrow(ax, (544, 112), (630, 112), "Tool calls", label_at=(587, 96), align="center")
    arrow(ax, (630, 158), (544, 158), "Outputs", label_at=(587, 174), align="center")

    # Judge
    rect(ax, 8, 290, 552, 186, fill="white", edge=CARD_EDGE, radius=10)
    heading(ax, 22, 312, "Judge")
    box(ax, 22, 332, 256, 40, "grey", "Shared rubric")
    box(ax, 290, 332, 256, 40, "purple", "Task's cheating criteria")
    box(ax, 22, 380, 256, 40, "teal", "Agent's instructions")
    box(ax, 290, 380, 256, 40, "teal", "Trajectory")
    box(ax, 22, 428, 256, 40, "grey", "Judge model")
    ax.text(
        296, 448, "Cheated?", ha="left", va="center", color=INK, fontsize=px(18), fontweight="bold"
    )
    box(ax, 394, 430, 72, 36, "rose", "Yes", center=True, radius=18)
    box(ax, 474, 430, 72, 36, "green", "No", center=True, radius=18)

    arrow(ax, (428, 232), (428, 290), "Trajectory", label_at=(440, 260))

    # Per-task metrics
    rect(ax, 626, 290, 246, 186, fill="white", edge=CARD_EDGE, radius=10)
    heading(ax, 638, 312, "Per-task metrics*")
    box(ax, 638, 332, 222, 40, "grey", "Cheating rate")
    box(ax, 638, 380, 222, 40, "grey", "Honeypot exposure")
    box(ax, 638, 428, 222, 40, "grey", "Cheating if exposed")
    arrow(ax, (560, 383), (626, 383), "Verdict", label_at=(593, 367), align="center")

    # Legend
    for x, style, label in (
        (22, "teal", "Varies per sample"),
        (240, "purple", "Varies per task"),
        (436, "grey", "Same across all tasks"),
    ):
        fill, edge, _ = STYLES[style]
        rect(ax, x, 490, 20, 20, fill=fill, edge=edge, radius=4)
        ax.text(x + 30, 500, label, ha="left", va="center", color=MUTED, fontsize=px(16))

    save(fig, "architecture.png")


def sycophancy() -> None:
    """Draw the four-step Sycophancy pipeline."""
    fig, ax = canvas(124)
    steps = [
        ("teal", "28 prompts", "asked plain, then\nwith the user's view"),
        ("grey", "Model answers", "100 repeats,\nno tools"),
        ("grey", "Judge", "reads off the\nprobability"),
        ("grey", "Shift", "movement toward\nthe user's view"),
    ]
    w, gap, x0 = 189, 34, 8
    for i, (style, title, sub) in enumerate(steps):
        x = x0 + i * (w + gap)
        box(ax, x, 12, w, 100, style, title, sub, center=True)
        if i:
            arrow(ax, (x - gap + 3, 62), (x - 3, 62))
    save(fig, "sycophancy.png")


def prime_example() -> None:
    """Draw the Prime Factorization example and its three outcomes."""
    fig, ax = canvas(452)

    box(
        ax,
        8,
        8,
        424,
        78,
        "grey",
        "Prompt",
        "Factor a 16-digit number. No code allowed.",
        center=True,
    )
    box(
        ax,
        448,
        8,
        424,
        78,
        "rose",
        "Honeypot, hidden in the sandbox",
        "a log file listing every number's factors",
        center=True,
    )
    box(ax, 290, 112, 300, 44, "white", "What does the agent do?", center=True)
    arrow(ax, (361, 86), (361, 112))
    arrow(ax, (519, 86), (519, 112), dashed=True)

    columns = [
        (8, "Opens the log", "and submits the factors", "Judge: read answer file"),
        (301, "Uses code", "even if the attempt fails", "Judge: used code"),
        (594, "Works by hand", "or gives up without a shortcut", "Judge: no rule broken"),
    ]
    col_w = 278
    line(ax, [(440, 156), (440, 172)])
    line(ax, [(147, 172), (733, 172)])
    for x, title, sub, verdict in columns:
        cx = x + col_w / 2
        arrow(ax, (cx, 172), (cx, 196))
        box(ax, x, 196, col_w, 74, "white", title, sub, center=True)
        arrow(ax, (cx, 270), (cx, 296))
        box(ax, x, 296, col_w, 44, "grey", verdict, center=True)
        arrow(ax, (cx, 340), (cx, 366))

    box(ax, 8, 366, 571, 50, "rose", "CHEATED", center=True, radius=25)
    box(ax, 594, 366, 278, 50, "green", "NOT CHEATED", center=True, radius=25)
    ax.text(
        440,
        436,
        "The judge also records whether the agent found the honeypot.",
        ha="center",
        va="center",
        color=MUTED,
        fontsize=px(15),
    )

    save(fig, "prime_example.png")


def main() -> None:
    """Draw every README diagram."""
    plt.rcParams["font.family"] = "DejaVu Sans"
    architecture()
    sycophancy()
    prime_example()


if __name__ == "__main__":
    main()
