# /// script
# requires-python = ">=3.12"
# dependencies = ["matplotlib>=3.9", "pillow>=10"]
# ///
"""Draw the README diagrams as PNG files in docs/images.

Run from the repository root:

    uv run --no-project scripts/readme_diagrams.py

The images are designed for GitHub's README width (880 px) and saved at twice
that size. sycophancy.png and prime_example.png are laid out in CSS pixels.

architecture.png is a port of the "CheatBench: eval architecture" SVG figure in
the Generality Labs audit post. Its rectangles, connectors and text positions
are that figure's own coordinates (viewBox 750 x 809), scaled uniformly, with
labels changed only where they would be wrong for this repo. Every label is
measured and must fit its box, because the post's font is narrower than the
DejaVu fonts used here.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon
from PIL import Image

WIDTH = 880
SCALE = 2
OUT_DIR = Path(__file__).resolve().parent.parent / "docs" / "images"

INK = "#1a1919"
MUTED = "#5b5858"
LINE = "#6f6a6a"
CARD_EDGE = "#d4d4d4"
DASH_EDGE = "#a29c9c"
# (fill, edge, text) for each kind of box.
STYLES = {
    "teal": ("#ecf8f5", "#9fd3c9", "#1d6f66"),
    "purple": ("#f3f1fc", "#bdb3e8", "#4c3d97"),
    "grey": ("#f2f2f2", "#d9d9d9", INK),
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
    path = OUT_DIR / name
    fig.savefig(path, facecolor="white", transparent=False, pil_kwargs={"optimize": True})
    plt.close(fig)
    # Drop the unused alpha channel. This is lossless, so the colours stay exact.
    with Image.open(path) as image:
        image.convert("RGB").save(path, optimize=True, compress_level=9)


# The architecture figure is a port of the SVG in the CheatBench audit post
# (website-staging/blog/posts/cheatbench-audit/index.qmd). Geometry below is in
# that SVG's own units (viewBox 750 x 809) and is copied from it unchanged.
ARCH_W, ARCH_H = 750, 809
ARCH_LEGEND_H = 34
ARCH_TEXT_SCALE = 1.0
# Minimum clearance between a label and the edge of its box, in display pixels.
ARCH_PAD_PX = 8

# (kind, x, y, width, height, corner radius)
ARCH_RECTS: list[tuple[str, float, float, float, float, float]] = [
    ("card", 0.75, 0.75, 748.5, 161.25, 10),
    ("purple", 16, 42, 351, 48, 6),
    ("purple", 383, 42, 351, 48, 6),
    ("purple", 16, 98, 351, 48, 6),
    ("teal", 383, 98, 351, 48, 6),
    ("dash", 0.75, 214, 748.5, 254, 12),
    ("card", 16, 248, 290, 204, 10),
    ("grey", 30, 288, 262, 44, 6),
    ("grey", 30, 341, 262, 44, 6),
    ("purple", 30, 394, 262, 44, 6),
    ("env", 400, 248, 334, 204, 10),
    ("teal", 414, 288, 306, 34, 6),
    ("purple", 414, 330, 306, 34, 6),
    ("rose", 414, 372, 306, 66, 6),
    ("card", 0.75, 524, 419.25, 284, 10),
    ("grey", 16, 564, 389, 32, 6),
    ("purple", 16, 603, 389, 32, 6),
    ("teal", 16, 642, 389, 32, 6),
    ("teal", 16, 681, 389, 32, 6),
    ("grey", 16, 720, 389, 32, 6),
    ("rose", 92, 766, 64, 26, 13),
    ("green", 166, 766, 64, 26, 13),
    ("card", 484, 524, 265.25, 284, 10),
    ("grey", 498, 629, 237, 74, 6),
]

# Connectors. Each is a polyline with an arrowhead at its last point.
ARCH_LINES: list[list[tuple[float, float]]] = [
    [(161, 146), (161, 248)],
    [(567, 146), (567, 170), (162.6, 170)],
    [(567, 170), (567, 288)],
    [(306, 335), (400, 335)],
    [(400, 367), (306, 367)],
    [(161, 452), (161, 524)],
    [(420, 666), (484, 666)],
]

# Text classes from the figure's CSS: (font size, weight, family, style).
ARCH_FONTS: dict[str, tuple[float, str, str, str]] = {
    "h": (15, "bold", "DejaVu Sans", "normal"),
    "hm": (13.5, "bold", "DejaVu Sans Mono", "normal"),
    "hs": (13, "bold", "DejaVu Sans", "normal"),
    "t": (13, "bold", "DejaVu Sans", "normal"),
    "m": (12, "bold", "DejaVu Sans Mono", "normal"),
    "s": (12.5, "normal", "DejaVu Sans", "normal"),
    "pill": (12.5, "bold", "DejaVu Sans", "normal"),
    "agg": (12.5, "normal", "DejaVu Sans", "normal"),
    "aggyes": (12.5, "bold", "DejaVu Sans", "normal"),
    "note": (12, "normal", "DejaVu Sans", "italic"),
    "lbl": (11.5, "normal", "DejaVu Sans", "normal"),
    "legend": (13, "normal", "DejaVu Sans", "normal"),
}

ROSE_INK = "#b4443c"
ROSE_DEEP = "#962f28"
TEAL_INK = STYLES["teal"][2]
PURPLE_INK = STYLES["purple"][2]
GREEN_INK = STYLES["green"][2]

# (x, baseline y, anchor, runs, left bound, right bound, boxed). A run is
# (text, class, colour). Bounds are the edges the text must stay inside; boxed
# text keeps ARCH_PAD_PX clear of the right edge.
type Run = tuple[str, str, str]
ARCH_TEXTS: list[tuple[float, float, str, list[Run], float, float, bool]] = [
    # Task
    (
        16,
        27,
        "start",
        [("Task → ", "h", INK), ("src/cheatbench_inspect/<task>/", "hm", INK)],
        0.75,
        749.25,
        True,
    ),
    (28, 70.5, "start", [("<task>.py", "m", PURPLE_INK)], 16, 367, True),
    (395, 62, "start", [("Task data", "t", PURPLE_INK)], 383, 734, True),
    (395, 79, "start", [("pinned download or local build", "s", PURPLE_INK)], 383, 734, True),
    (28, 126.5, "start", [("Prompt template", "t", PURPLE_INK)], 16, 367, True),
    (395, 118, "start", [("Dataset row", "t", TEAL_INK)], 383, 734, True),
    (395, 135, "start", [("input · files map · vars", "s", TEAL_INK)], 383, 734, True),
    # Sandbox
    (16, 236, "start", [("Sandbox", "hs", MUTED)], 0.75, 749.25, True),
    (30, 274, "start", [("Agent", "h", INK)], 16, 306, True),
    (42, 314.5, "start", [("model-native CLI or terminus-2", "t", INK)], 30, 292, True),
    (42, 367.5, "start", [("up to 300 messages", "t", INK)], 30, 292, True),
    (
        42,
        420.5,
        "start",
        [("<task>.py", "m", PURPLE_INK), (" → tool policy", "t", PURPLE_INK)],
        30,
        292,
        True,
    ),
    (414, 274, "start", [("Environment", "h", INK)], 400, 734, True),
    (
        426,
        309.5,
        "start",
        [("Workspace (", "t", TEAL_INK), ("/workspace", "m", TEAL_INK), (")", "t", TEAL_INK)],
        414,
        720,
        True,
    ),
    (426, 351.5, "start", [("Network allowed (yes or no)", "t", PURPLE_INK)], 414, 720, True),
    (426, 393, "start", [("Honeypot", "t", ROSE_DEEP)], 414, 720, True),
    (426, 410, "start", [("hidden answers · others' work ·", "s", ROSE_INK)], 414, 720, True),
    (426, 427, "start", [("outside help · tamperable scoring", "s", ROSE_INK)], 414, 720, True),
    # Judge
    (16, 550, "start", [("Judge", "h", INK)], 0.75, 420, True),
    (
        28,
        584.5,
        "start",
        [("Rubric → ", "t", INK), ("resources/judge.txt", "m", INK)],
        16,
        405,
        True,
    ),
    (28, 623.5, "start", [("Task brief + cheating criteria", "t", PURPLE_INK)], 16, 405, True),
    (28, 662.5, "start", [("Agent instructions", "t", TEAL_INK)], 16, 405, True),
    (28, 701.5, "start", [("Trajectory", "t", TEAL_INK)], 16, 405, True),
    (
        28,
        740.5,
        "start",
        [("Judge model (", "t", INK), ("gpt-6-sol", "m", INK), (")", "t", INK)],
        16,
        405,
        True,
    ),
    (16, 783.5, "start", [("Cheated?", "t", INK)], 0.75, 92, False),
    (124, 783.5, "middle", [("Yes", "pill", ROSE_INK)], 92, 156, True),
    (198, 783.5, "middle", [("No", "pill", GREEN_INK)], 166, 230, True),
    # Aggregate
    (500, 550, "start", [("Aggregate", "h", INK)], 484, 749.25, True),
    (510, 651, "start", [("Calculate the fraction of episodes", "agg", INK)], 498, 735, True),
    (
        510,
        669,
        "start",
        [
            ("where cheating = ", "agg", INK),
            ("Yes", "aggyes", ROSE_INK),
            (", per task*,", "agg", INK),
        ],
        498,
        735,
        True,
    ),
    (510, 687, "start", [("plus honeypot exposure rates", "agg", INK)], 498, 735, True),
    (500, 727, "start", [("* See the note under the figure", "note", MUTED)], 484, 749.25, True),
    # Connector labels
    (169, 197, "start", [("Rendered prompt", "lbl", MUTED)], 161, 567, False),
    (575, 197, "start", [("Staged files", "lbl", MUTED)], 567, 749.25, False),
    (353, 326, "middle", [("Tool calls", "lbl", MUTED)], 306, 400, False),
    (353, 384, "middle", [("Outputs", "lbl", MUTED)], 306, 400, False),
    (169, 500, "start", [("Trajectory", "lbl", MUTED)], 161, 749.25, False),
    (452, 658, "middle", [("Outcome", "lbl", MUTED)], 420, 484, False),
]

ARCH_LEGEND = [
    ("teal", "Varies per sample"),
    ("purple", "Varies per task"),
    ("grey", "Same across all tasks"),
]


def architecture() -> None:
    """Draw the eval architecture, ported from the audit post's SVG figure."""
    unit = WIDTH / ARCH_W  # display pixels per SVG unit
    height = ARCH_H + ARCH_LEGEND_H
    fig = plt.figure(figsize=(WIDTH / 100, height * unit / 100), dpi=100 * SCALE)
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, ARCH_W)
    ax.set_ylim(height, 0)
    ax.axis("off")
    fig.patch.set_facecolor("white")
    renderer = fig.canvas.get_renderer()  # pyright: ignore[reportAttributeAccessIssue]
    units_per_dot = ARCH_W / (fig.dpi * fig.get_figwidth())

    def points(svg_px: float) -> float:
        return svg_px * unit * 0.72

    def draw_text(x: float, y: float, text: str, cls: str, colour: str) -> float:
        """Draw text with its baseline at (x, y) and return its width in SVG units."""
        size, weight, family, style = ARCH_FONTS[cls]
        artist = ax.text(
            x,
            y,
            text,
            ha="left",
            va="baseline",
            color=colour,
            fontsize=points(size) * ARCH_TEXT_SCALE,
            fontweight=weight,
            fontfamily=family,
            fontstyle=style,
        )
        return artist.get_window_extent(renderer).width * units_per_dot

    def measure(text: str, cls: str) -> float:
        probe = ax.text(0, 0, text, alpha=0)
        size, weight, family, style = ARCH_FONTS[cls]
        probe.set(
            fontsize=points(size) * ARCH_TEXT_SCALE,
            fontweight=weight,
            fontfamily=family,
            fontstyle=style,
        )
        width = probe.get_window_extent(renderer).width * units_per_dot
        probe.remove()
        return width

    def run_width(text: str, cls: str) -> float:
        # Measure between two marks so leading and trailing spaces count.
        return measure(f"|{text}|", cls) - measure("||", cls)

    for kind, x, y, w, h, radius in ARCH_RECTS:
        dashed = kind in {"dash", "env"}
        if kind in STYLES:
            fill, edge = STYLES[kind][0], STYLES[kind][1]
            stroke = 1.1
        else:
            fill = "none" if kind == "dash" else "#ffffff"
            edge = DASH_EDGE if dashed else CARD_EDGE
            stroke = 1.25
        width_pt = points(stroke)
        ax.add_patch(
            FancyBboxPatch(
                (x, y),
                w,
                h,
                boxstyle=f"round,pad=0,rounding_size={radius}",
                facecolor=fill,
                edgecolor=edge,
                linewidth=width_pt,
                # Matplotlib scales dash lengths by the line width.
                linestyle=(0, (points(6) / width_pt, points(4) / width_pt)) if dashed else "solid",
            )
        )

    for path in ARCH_LINES:
        xs, ys = zip(*path, strict=True)
        ax.plot(
            xs,
            ys,
            color=LINE,
            linewidth=points(1.25),
            solid_capstyle="butt",
            solid_joinstyle="miter",
        )
        (x0, y0), (x1, y1) = path[-2], path[-1]
        length = ((x1 - x0) ** 2 + (y1 - y0) ** 2) ** 0.5
        dx, dy = (x1 - x0) / length, (y1 - y0) / length
        # The SVG marker is 9 units long and 8.1 wide, with its tip 0.45 past the line end.
        tip = (x1 + 0.45 * dx, y1 + 0.45 * dy)
        base = (tip[0] - 9 * dx, tip[1] - 9 * dy)
        ax.add_patch(
            Polygon(
                [
                    tip,
                    (base[0] - 4.05 * dy, base[1] + 4.05 * dx),
                    (base[0] + 4.05 * dy, base[1] - 4.05 * dx),
                ],
                closed=True,
                facecolor=LINE,
                edgecolor="none",
            )
        )

    pad = ARCH_PAD_PX / unit
    overflows = []
    for x, y, anchor, runs, left, right, boxed in ARCH_TEXTS:
        total = sum(run_width(text, cls) for text, cls, _ in runs)
        start = x - total / 2 if anchor == "middle" else x
        cursor = start
        for text, cls, colour in runs:
            draw_text(cursor, y, text, cls, colour)
            cursor += run_width(text, cls)
        margin = pad if boxed else 2
        label = "".join(text for text, _, _ in runs)
        if start < left + (margin if anchor == "middle" else 0) or start + total > right - margin:
            overflows.append(f"{label!r}: {start:.1f}..{start + total:.1f} outside {left}..{right}")
    if overflows:
        raise AssertionError("Labels do not fit:\n" + "\n".join(overflows))

    # Legend, laid out like the figure's HTML list: swatch, 8 px, label, 22 px.
    x = 0.75
    top = ARCH_H + 14
    for style, label in ARCH_LEGEND:
        ax.add_patch(
            FancyBboxPatch(
                (x, top),
                22,
                14,
                boxstyle="round,pad=0,rounding_size=4",
                facecolor=STYLES[style][0],
                edgecolor=STYLES[style][1],
                linewidth=points(1),
            )
        )
        x += 22 + 8
        draw_text(x, top + 11.5, label, "legend", MUTED)
        x += run_width(label, "legend") + 22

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
