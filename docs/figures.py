"""
Draws the figures of docs/pipeline.md into docs/figures/*.svg in the style of The WebGPU Sourcebook: workgroups as
boxes with a bar of workgroup memory and circles for invocations, matrices as grids of elements between two vertical
bars, all in black and shades of gray.

python docs/figures.py              # writes docs/figures/*.svg
python docs/figures.py --png DIR    # also writes PNG previews into DIR
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch, Rectangle

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        # text stays text in the SVG, and the ids do not change between runs
        "svg.fonttype": "none",
        "svg.hashsalt": "pipeline",
    }
)

FIGURES = Path(__file__).parent / "figures"

# inches per unit of the figure coordinates, y points down
UNIT = 0.3

BLACK = "#000000"
# the background of a group of boxes, padding
LIGHT = "#ececec"
GRAY = "#c8c8c8"
DARK = "#8a8a8a"
# invocations
CIRCLE = "#a8a8a8"

SUBSCRIPTS = str.maketrans("0123456789", "₀₁₂₃₄₅₆₇₈₉")

png_dir = None

# the functions that draw the figures, in the order of the document
FIGURE_FUNCTIONS = []


def figure(draw):
    """registers a function that draws one figure"""
    FIGURE_FUNCTIONS.append(draw)
    return draw


def new_figure(width: float, height: float):
    """an empty figure of width by height units"""
    fig = plt.figure(figsize=(width * UNIT, height * UNIT))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, width)
    ax.set_ylim(height, 0)
    ax.set_axis_off()
    return fig, ax


def save(fig, name: str):
    FIGURES.mkdir(exist_ok=True)
    fig.savefig(FIGURES / f"{name}.svg", facecolor="white", metadata={"Date": None})
    if png_dir is not None:
        fig.savefig(png_dir / f"{name}.png", facecolor="white", dpi=110)
    plt.close(fig)


def text(ax, x: float, y: float, s: str, size: float = 9, **kwargs):
    kwargs = {"ha": "center", "va": "center", "color": BLACK, **kwargs}
    ax.text(x, y, s, fontsize=size, **kwargs)


def box(ax, x: float, y: float, width: float, height: float, label: str = "", fill: str = "white",
        lw: float = 1.0, size: float = 8, **kwargs):
    """a rectangle with a label at its center"""
    ax.add_patch(Rectangle((x, y), width, height, facecolor=fill, edgecolor=BLACK, lw=lw))
    if label:
        text(ax, x + width / 2, y + height / 2, label, size=size, **kwargs)


ARROW = "-|>,head_length=0.5,head_width=0.22"


def arrow(ax, start: tuple, end: tuple, dashed: bool = False, lw: float = 1.0):
    ax.annotate("", xy=end, xytext=start, arrowprops={"arrowstyle": ARROW, "color": BLACK, "lw": lw,
                                                      "linestyle": "--" if dashed else "-", "shrinkA": 0, "shrinkB": 0})


def callout(ax, s: str, target: tuple, position: tuple, size: float = 9, **kwargs):
    """a label at position with an arrow to target"""
    kwargs = {"ha": "center", "va": "center", **kwargs}
    ax.annotate(s, xy=target, xytext=position, fontsize=size, **kwargs,
                arrowprops={"arrowstyle": ARROW, "color": BLACK, "lw": 1.0, "shrinkA": 4, "shrinkB": 0})


def bracket(ax, x0: float, x1: float, y: float, label: str, below: bool = False, size: float = 8):
    """a horizontal bracket from x0 to x1, its ends toward the boxes it spans and its label away from them"""
    sign = -1 if below else 1
    ax.plot([x0, x0, x1, x1], [y + 0.25 * sign, y, y, y + 0.25 * sign], color=BLACK, lw=0.9)
    text(ax, (x0 + x1) / 2, y - 0.45 * sign, label, size=size)


def vertical_bracket(ax, y0: float, y1: float, x: float, label: str, size: float = 8):
    """a vertical bracket from y0 to y1 with its ends to the right and its label to the left"""
    ax.plot([x + 0.25, x, x, x + 0.25], [y0, y0, y1, y1], color=BLACK, lw=0.9)
    text(ax, x - 0.3, (y0 + y1) / 2, label, size=size, ha="right")


def element(symbol: str, row: int, col: int) -> str:
    """the symbol with the row and the column as subscripts"""
    return symbol + f"{row}{col}".translate(SUBSCRIPTS)


def element_labels(symbol: str, n_rows: int, n_cols: int, transposed: bool = False) -> list[list[str]]:
    """the elements of a matrix, or of the transpose of the matrix with transposed"""
    return [[element(symbol, c, r) if transposed else element(symbol, r, c) for c in range(n_cols)]
            for r in range(n_rows)]


def matrix(ax, x: float, y: float, labels: list[list[str]], width: float = 1.5, height: float = 1.1,
           size: float = 10, **kwargs):
    """elements at the centers of cells of width by height from (x, y), between two vertical bars"""
    n_rows, n_cols = len(labels), len(labels[0])
    for row in range(n_rows):
        for col in range(n_cols):
            text(ax, x + (col + 0.5) * width, y + (row + 0.5) * height, labels[row][col], size=size, **kwargs)
    for bar_x in (x - 0.15, x + n_cols * width + 0.15):
        ax.plot([bar_x, bar_x], [y - 0.15, y + n_rows * height + 0.15], color=BLACK, lw=1.4)


def outline(ax, x: float, y: float, width: float, height: float, dashed: bool = False):
    """a rounded box around a row or a column of elements"""
    ax.add_patch(FancyBboxPatch((x + 0.06, y + 0.06), width - 0.12, height - 0.12,
                                boxstyle=f"round,pad=0,rounding_size={min(width, height) * 0.45}",
                                facecolor="none", edgecolor=BLACK, lw=1.3, linestyle="--" if dashed else "-"))


def ring(ax, x: float, y: float, radius: float = 0.5):
    """a circle around an element"""
    ax.add_patch(Circle((x, y), radius, facecolor="none", edgecolor=BLACK, lw=1.3))


def invocation(ax, x: float, y: float, label: str = "", radius: float = 0.6):
    ax.add_patch(Circle((x, y), radius, facecolor=CIRCLE, edgecolor=BLACK, lw=1.2))
    if label:
        text(ax, x, y, label, size=9, weight="bold")


def workgroup_memory(ax, x: float, y: float, width: float):
    """the bar of workgroup memory at the top of a workgroup"""
    ax.add_patch(Rectangle((x, y), width, 0.6, facecolor="white", edgecolor=BLACK, lw=1.0))
    ax.add_patch(Rectangle((x + 0.15, y + 0.15), width - 0.3, 0.3, facecolor=DARK, edgecolor="none"))


def node(ax, x: float, y: float, width: float, height: float, label: str = "", kind: str = "kernel",
         size: float = 8.5):
    """
    a box of a figure that shows the order of the work: a kernel or a method that runs kernels (white), a buffer on
    the GPU (gray), or work or data on the CPU (rounded)
    """
    if kind == "cpu":
        ax.add_patch(FancyBboxPatch((x, y), width, height, boxstyle=f"round,pad=0,rounding_size={min(height, 1.2) / 2}",
                                    facecolor="white", edgecolor=BLACK, lw=1.0))
        if label:
            text(ax, x + width / 2, y + height / 2, label, size=size)
    else:
        box(ax, x, y, width, height, label, fill=GRAY if kind == "buffer" else "white",
            lw=1.4 if kind == "kernel" else 1.0, size=size)


def flow_legend(ax, x: float, y: float, kinds: dict[str, str]):
    """a row with a small box of each kind and what it is"""
    for kind, label in kinds.items():
        node(ax, x, y - 0.4, 1.3, 0.8, kind=kind)
        text(ax, x + 1.7, y, label, size=8.5, ha="left")
        x += 1.7 + 0.2 * len(label) + 1.4


def legend(ax, x: float, y: float, fill: str, label: str):
    box(ax, x, y - 0.35, 0.9, 0.7, fill=fill)
    text(ax, x + 1.3, y, label, size=9, ha="left")


# the pipeline


@figure
def pipeline_overview():
    """the steps of the pipeline, the buffers that connect them, and the sections that describe them"""
    fig, ax = new_figure(36, 27.6)
    cx, w, h, step = 12.6, 11.6, 1.6, 2.35
    rows = [
        ("raw movie, int16 frames", "cpu"),
        ("MotionCorrection (Section 3)", "kernel"),
        ("motion corrected movie, int16,\nin tiles of 16 pixels (Section 2.1)", "buffer"),
        ("Compressor (Section 4)", "kernel"),
        ("U and V: a masknmf CompressionArray", "cpu"),
        ("CompressionBuffers (Section 2.2):\nU per 16-by-16 cell, V", "buffer"),
        ("Demixer.initialize_signals (Section 5)", "kernel"),
        ("SignalBuffers (Section 2.3):\nA, C, b, q0 and q1", "buffer"),
        ("Demixer.demix (Section 6): ring model,\nHALS, support updates", "kernel"),
        ("Demixer.get_results", "kernel"),
        ("masknmf DemixingResults", "cpu"),
    ]
    tops = [0.5 + i * step for i in range(len(rows))]
    for i, (label, kind) in enumerate(rows):
        node(ax, cx, tops[i], w, h, label, kind)
        if i > 0 and i != 8:
            arrow(ax, (cx + w / 2, tops[i - 1] + h), (cx + w / 2, tops[i]))
    # the demixing reads and writes the signals
    arrow(ax, (cx + w / 2 - 1.5, tops[7] + h), (cx + w / 2 - 1.5, tops[8]))
    arrow(ax, (cx + w / 2 + 1.5, tops[8]), (cx + w / 2 + 1.5, tops[7] + h))
    # the filtered compression
    rx, rw = 26.4, 9.2
    node(ax, rx, tops[5], rw, h, "CompressionFilters (Section 4)")
    node(ax, rx, tops[6], rw, h, "filtered CompressionBuffers:\nthe same U, a new V", "buffer")
    arrow(ax, (cx + w, tops[5] + h / 2), (rx, tops[5] + h / 2))
    arrow(ax, (rx + rw / 2, tops[5] + h), (rx + rw / 2, tops[6]))
    arrow(ax, (rx, tops[6] + h / 2), (cx + w, tops[6] + h / 2))
    # the viewer
    lx, lw = 0.5, 10.0
    node(ax, lx, tops[7], lw, h, "DemixingFrames (Section 8):\nframes into textures")
    ax.plot([cx, lx + lw / 2], [tops[5] + h / 2] * 2, color=BLACK, lw=1.0)
    arrow(ax, (lx + lw / 2, tops[5] + h / 2), (lx + lw / 2, tops[7]))
    arrow(ax, (cx, tops[7] + h / 2), (lx + lw, tops[7] + h / 2))
    flow_legend(ax, 0.5, tops[-1] + h + 1.2, {"kernel": "a class or a method that runs kernels",
                                               "buffer": "buffers on the GPU", "cpu": "data on the CPU"})
    save(fig, "pipeline_overview")


# Compute Shaders


@figure
def workgroups_and_invocations():
    """the storage buffers above a 2-by-2 grid of workgroups of three invocations"""
    fig, ax = new_figure(31, 16)
    left, width = 8.5, 14.0
    box(ax, left, 0.5, width, 2.3, lw=1.5)
    box(ax, left + 0.4, 0.95, width - 0.8, 1.4, "Storage buffers", fill=GRAY, size=10, weight="bold")
    box(ax, left, 3.8, width, 11.6, fill=LIGHT, lw=1.5)
    trunk = left + width / 2
    rows, cols = (4.6, 10.0), (left + 0.9, trunk + 0.6)
    for wy in rows:
        for wx in cols:
            box(ax, wx, wy, 5.5, 4.0, lw=1.5)
            workgroup_memory(ax, wx + 0.45, wy + 0.4, 4.6)
            for i in range(3):
                invocation(ax, wx + 1.25 + 1.5 * i, wy + 2.55)
            text(ax, wx + 2.75, wy + 4.55, f"workgroup ({cols.index(wx)}, {rows.index(wy)})", size=8)
        ax.plot([cols[0] + 5.5, cols[1]], [wy + 2.0, wy + 2.0], color=BLACK, lw=1.5)
    ax.plot([trunk, trunk], [3.8, rows[1] + 2.0], color=BLACK, lw=1.5)
    arrow(ax, (trunk, 3.8), (trunk, 2.8), lw=1.5)
    callout(ax, "Workgroup\nmemory", (cols[0] + 0.45, rows[0] + 0.7), (3.6, 3.6))
    callout(ax, "Workgroup", (cols[0], rows[0] + 3.0), (3.6, rows[0] + 4.6))
    callout(ax, "Invocation", (cols[1] + 4.25 + 0.45, rows[0] + 2.55 - 0.45), (27.0, 3.6))
    save(fig, "workgroups_and_invocations")


@figure
def invocation_ids():
    """two workgroups of four invocations, their IDs, and the element of out that each invocation writes"""
    fig, ax = new_figure(31, 11.4)
    left, cell = 3.5, 3.0
    for i in range(8):
        box(ax, left + i * cell, 0.8, cell, 1.1, f"out[{i}]", size=8.5)
    text(ax, left - 0.4, 1.35, "Storage\nbuffer out", size=8.5, ha="right")
    for w in range(2):
        wx = left + 0.1 + w * 12.3
        box(ax, wx, 3.6, 11.6, 4.9, lw=1.5)
        text(ax, wx + 5.8, 9.1, f"workgroup {w}: wid.x = {w}", size=9)
        for lid in range(4):
            x = wx + 1.45 + 2.9 * lid
            gid = 4 * w + lid
            invocation(ax, x, 5.4, str(lid), radius=0.7)
            text(ax, x, 7.0, f"gid.x = {gid}", size=8)
            arrow(ax, (x, 4.7), (left + (gid + 0.5) * cell, 1.9))
    text(ax, left + 12.0, 10.5, "The number in each circle is lid, and gid.x = 4 wid.x + lid", size=9)
    save(fig, "invocation_ids")


# Matrices


@figure
def matrix_notation():
    """a 3-by-4 matrix, its rows and columns, and element (1, 2)"""
    fig, ax = new_figure(28, 6.4)
    x, y, w, h = 5.5, 2.2, 1.5, 1.1
    matrix(ax, x, y, element_labels("x", 3, 4), w, h)
    arrow(ax, (x, y - 0.9), (x + 4 * w, y - 0.9), dashed=True)
    text(ax, x + 2 * w, y - 1.55, "4 columns")
    arrow(ax, (x - 0.9, y), (x - 0.9, y + 3 * h), dashed=True)
    text(ax, x - 1.3, y + 1.5 * h, "3 rows", ha="right")
    ring(ax, x + 2.5 * w, y + 1.5 * h)
    for i, line in enumerate(["The matrix has 3 rows and 4 columns.", "It is a 3-by-4 matrix.",
                              "The circled element, x₁₂, is element (1, 2)."]):
        text(ax, x + 4 * w + 1.4, y + (0.5 + i) * h, line, ha="left")
    save(fig, "matrix_notation")


@figure
def matrix_transpose():
    """X and its transpose, column 2 of X becomes row 2 of the transpose"""
    fig, ax = new_figure(28, 8.0)
    w, h = 1.5, 1.1
    cx, tx, y = 2.0, 16.0, 2.2
    matrix(ax, cx, y, element_labels("x", 3, 4), w, h)
    outline(ax, cx + 2 * w, y - 0.05, w, 3 * h + 0.1, dashed=True)
    callout(ax, "Column 2", (cx + 2.5 * w, y - 0.05), (cx + 2.5 * w, 0.5))
    text(ax, cx + 2 * w, y + 3 * h + 0.9, "X, a 3-by-4 matrix")
    arrow(ax, (cx + 4 * w + 1.0, y + 2.0), (tx - 1.4, y + 2.0))
    text(ax, (cx + 4 * w + tx - 0.4) / 2, y + 1.4, "transpose")
    matrix(ax, tx, y, element_labels("x", 4, 3, transposed=True), w, h)
    outline(ax, tx - 0.05, y + 2 * h, 3 * w + 0.1, h)
    callout(ax, "Row 2", (tx + 3 * w + 0.05, y + 2.5 * h), (tx + 3 * w + 2.6, y + 2.5 * h))
    text(ax, tx + 1.5 * w, y + 4 * h + 0.9, "Xᵀ, a 4-by-3 matrix")
    save(fig, "matrix_transpose")


@figure
def matrix_product():
    """element (1, 2) of A X is the dot product of row 1 of A and column 2 of X"""
    fig, ax = new_figure(33, 7.6)
    w, h, y = 1.5, 1.1, 1.6
    ax_, xx, px = 1.2, 9.6, 19.8
    matrix(ax, ax_, y, element_labels("a", 4, 3), w, h)
    outline(ax, ax_ - 0.05, y + h, 3 * w + 0.1, h)
    text(ax, ax_ + 1.5 * w, y + 4 * h + 0.9, "A, a 4-by-3 matrix")
    text(ax, (ax_ + 3 * w + xx) / 2, y + 2 * h, "×", size=12)
    matrix(ax, xx, y + 0.5 * h, element_labels("x", 3, 4), w, h)
    outline(ax, xx + 2 * w, y + 0.45 * h, w, 3 * h + 0.1, dashed=True)
    text(ax, xx + 2 * w, y + 4 * h + 0.9, "X, a 3-by-4 matrix")
    text(ax, (xx + 4 * w + px) / 2, y + 2 * h, "=", size=12)
    matrix(ax, px, y, [["•"] * 4 for _ in range(4)], w, h)
    ring(ax, px + 2.5 * w, y + 1.5 * h)
    text(ax, px + 2 * w, y + 4 * h + 0.9, "AX, a 4-by-4 matrix")
    callout(ax, "Element (1, 2)", (px + 2.5 * w + 0.3, y + 1.5 * h - 0.42), (px + 4 * w + 2.9, y + h))
    save(fig, "matrix_product")


@figure
def buffer_layout():
    """a 2-by-6 matrix stored row by row in a buffer, each row padded to 8 values"""
    fig, ax = new_figure(32, 6.2)
    w, h = 1.4, 1.1
    mx, my = 1.4, 1.6
    matrix(ax, mx, my, element_labels("v", 2, 6), w, h)
    text(ax, mx + 3 * w, my + 2 * h + 0.9, "V, a 2-by-6 matrix")
    arrow(ax, (mx + 6 * w + 0.6, my + h), (12.0, my + h))
    bx, cell = 12.4, 1.2
    labels = [element("v", r, c) if c < 6 else "0" for r in range(2) for c in range(8)]
    for i, label in enumerate(labels):
        box(ax, bx + i * cell, my + 0.5 * h, cell, h, label, fill=LIGHT if i % 8 >= 6 else "white", size=10)
        text(ax, bx + (i + 0.5) * cell, my + 1.5 * h + 0.45, str(i), size=7.5)
    for r in range(2):
        bracket(ax, bx + 8 * r * cell + 0.05, bx + 8 * (r + 1) * cell - 0.05, my - 0.1, f"row {r}")
    for v in range(4):
        bracket(ax, bx + 4 * v * cell + 0.05, bx + 4 * (v + 1) * cell - 0.05, my + 1.5 * h + 1.15, f"vec4 {v}",
                below=True)
    text(ax, bx - 0.3, my + 1.5 * h + 0.45, "index", size=7.5, ha="right")
    save(fig, "buffer_layout")


@figure
def movie_matrix():
    """the pixels of a frame, numbered row by row, become a column of the movie"""
    fig, ax = new_figure(31, 9.6)
    px, py, s = 1.6, 3.4, 1.6
    for r in range(2):
        for c in range(3):
            box(ax, px + c * s, py + r * s, s, s, str(3 * r + c), fill=LIGHT, size=10)
    text(ax, px + 1.5 * s, py + 2 * s + 0.7, "frame 2, 6 pixels")
    arrow(ax, (px + 3 * s + 0.7, py + s), (12.2, py + s))
    yx, yy, w, h = 13.2, 1.6, 1.9, 1.0
    labels = [[f"y{str(x).translate(SUBSCRIPTS)}({t})" for t in range(4)] for x in range(6)]
    matrix(ax, yx, yy, labels, w, h, style="italic")
    outline(ax, yx + 2 * w, yy - 0.05, w, 6 * h + 0.1)
    outline(ax, yx - 0.05, yy + 4 * h, 4 * w + 0.1, h, dashed=True)
    callout(ax, "Column 2: frame 2", (yx + 2.5 * w, yy - 0.05), (yx + 2.5 * w, 0.45))
    callout(ax, "Row 4: pixel 4\nin the 4 frames", (yx + 4 * w + 0.05, yy + 4.5 * h), (yx + 4 * w + 3.6, yy + 4.5 * h))
    text(ax, yx + 2 * w, yy + 6 * h + 0.9, "Y, a 6-by-4 matrix")
    save(fig, "movie_matrix")


# Running Kernels


@figure
def compute_shader_objects():
    """the objects that a ComputeShader creates from its inputs, and the compute pass that encode records"""
    fig, ax = new_figure(37, 11.2)
    mono = {"family": "monospace", "size": 8.5}
    inputs = [(1.6, "WGSL code"), (4.6, "set_constant(name, value)"), (7.8, "set_resource(index, buffer)"),
              (8.9, "set_uniform(index, rows)")]
    for y, label in inputs:
        text(ax, 9.6, y, label, ha="right", **mono)
    ox, ow = 10.6, 8.2
    box(ax, ox, 0.9, ow, 1.4, "shader module", size=9, lw=1.4)
    box(ax, ox, 3.8, ow, 1.6, "compute pipeline:\nthe entry point and the\noverridden variables", size=8.5, lw=1.4)
    box(ax, ox, 7.0, ow, 2.7, "bind groups: the storage\nand uniform buffers, one\nbind group for each row\n"
                              "of the uniforms", size=8.5, lw=1.4)
    for y, _ in inputs[:2]:
        arrow(ax, (9.8, y), (ox, y))
    arrow(ax, (9.8, 7.8), (ox, 7.8))
    arrow(ax, (9.8, 8.9), (ox, 8.9))
    arrow(ax, (ox + ow / 2, 2.3), (ox + ow / 2, 3.8))
    px, pw = 21.2, 10.2
    text(ax, px + pw / 2, 1.9, "encode(encoder, nx, ny, nz,\n       uniform_entry)", **mono)
    box(ax, px, 3.0, pw, 6.0, lw=1.4)
    text(ax, px + pw / 2, 3.7, "a compute pass", size=9, weight="bold")
    for i, line in enumerate(["set_pipeline(pipeline)", "set_bind_group(0, bind group)", "dispatch_workgroups(",
                              "    nx, ny, nz)", "end()"]):
        text(ax, px + 0.6, 4.8 + 0.85 * i, line, ha="left", **mono)
    arrow(ax, (ox + ow, 4.6), (px, 4.6))
    arrow(ax, (ox + ow, 8.35), (px, 8.35))
    qx = 33.2
    box(ax, qx, 5.2, 3.4, 1.6, "queue\nsubmit", size=9, lw=1.4)
    arrow(ax, (px + pw, 6.0), (qx, 6.0))
    save(fig, "compute_shader_objects")


@figure
def uniform_rows():
    """the uniform buffer of temporal_hals.wgsl with one row per group, and the dispatch that reads each row"""
    fig, ax = new_figure(34, 13.6)
    left, cell, top, h = 4.0, 2.4, 2.2, 1.3
    words = ["start\n= 0", "count\n= 2", "", "", "", "", "", "", "start\n= 2", "count\n= 1", "", ""]
    for i, label in enumerate(words):
        box(ax, left + i * cell, top, cell, h, label, fill="white" if label else LIGHT, size=8)
        text(ax, left + (i + 0.5) * cell, top + h + 0.45, str(4 * i), size=7.5)
    text(ax, left - 0.3, top + h + 0.45, "byte", size=7.5, ha="right")
    bracket(ax, left + 0.05, left + 4 * cell - 0.05, top - 0.1, "row 0, offset 0: group 0")
    bracket(ax, left + 8 * cell + 0.05, left + 12 * cell - 0.05, top - 0.1, "row 1, offset 32: group 1")
    text(ax, left + 6 * cell, top - 0.55, "padding to the\noffset alignment", size=7.5)
    for g, (count, signals) in enumerate([(2, "signals 0 and 2"), (1, "signal 1")]):
        x = left + 8 * g * cell
        box(ax, x, 6.0, 4 * cell, 1.6, f"bind group {g}: the 16 bytes\nat offset {32 * g}", size=8.5, lw=1.2)
        arrow(ax, (x + 2 * cell, 6.0), (x + 2 * cell, top + h + 0.85))
        box(ax, x - 1.0, 9.4, 4 * cell + 2.0, 2.0, "", lw=1.4)
        text(ax, x + 2 * cell, 10.0, f"encode(encoder, nx, {count},", family="monospace", size=8.5)
        text(ax, x + 2 * cell, 10.8, f"       uniform_entry={g})", family="monospace", size=8.5)
        text(ax, x + 2 * cell, 12.2, f"group {g}: the workgroups of {signals}", size=8.5)
        arrow(ax, (x + 2 * cell, 9.4), (x + 2 * cell, 7.6))
    save(fig, "uniform_rows")


# gemm_nt


@figure
def gemm_nt_product():
    """element (1, 2) of out is the dot product of row 1 of a and row 2 of b"""
    fig, ax = new_figure(35, 7.6)
    w, h, y = 1.5, 1.1, 1.6
    ax_, bx, ox = 2.6, 11.4, 20.6
    matrix(ax, ax_, y, element_labels("a", 4, 4), w, h)
    outline(ax, ax_ - 0.05, y + h, 4 * w + 0.1, h)
    text(ax, ax_ + 2 * w, y + 4 * h + 0.9, "a, an M-by-K matrix")
    callout(ax, "Row 1", (ax_ - 0.1, y + 1.5 * h), (0.9, y + 1.5 * h))
    matrix(ax, bx, y, element_labels("b", 4, 4), w, h)
    outline(ax, bx - 0.05, y + 2 * h, 4 * w + 0.1, h)
    text(ax, bx + 2 * w, y + 4 * h + 0.9, "b, an N-by-K matrix")
    callout(ax, "Row 2", (bx + 4 * w + 0.05, y + 2.5 * h), (bx + 4 * w + 1.9, y + 3.9 * h))
    matrix(ax, ox, y, [["•"] * 4 for _ in range(4)], w, h)
    ring(ax, ox + 2.5 * w, y + 1.5 * h)
    text(ax, ox + 2 * w, y + 4 * h + 0.9, "out = a bᵀ, an M-by-N matrix")
    callout(ax, "Element (1, 2)", (ox + 2.5 * w + 0.3, y + 1.5 * h - 0.42), (ox + 4 * w + 2.9, y + h))
    save(fig, "gemm_nt_product")


@figure
def gemm_nt_workgroups():
    """the 128-by-128 submatrices of a 384-by-640 out, the workgroup of each, and the rows that one of them reads"""
    fig, ax = new_figure(35, 13.4)
    top, band = 3.4, 1.7
    for r in range(3):
        box(ax, 0.6, top + r * band, 4.2, band, f"rows {128 * r} to {128 * r + 127}", fill=GRAY if r == 1 else "white")
    text(ax, 2.7, top - 0.7, "a, 384-by-K")
    for r in range(5):
        box(ax, 6.2, top + r * band, 4.2, band, f"rows {128 * r} to {128 * r + 127}", fill=GRAY if r == 4 else "white")
    text(ax, 8.3, top - 0.7, "b, 640-by-K")
    ox, cell = 15.0, 2.5
    for r in range(3):
        text(ax, ox - 0.3, top + (r + 0.5) * cell, f"rows {128 * r}\nto {128 * r + 127}", size=7.5, ha="right")
        for c in range(5):
            fill = GRAY if (r, c) == (1, 4) else "white"
            box(ax, ox + c * cell, top + r * cell, cell, cell, f"({r}, {c})", fill=fill, size=9)
    for c in range(5):
        text(ax, ox + (c + 0.5) * cell, top - 0.7, f"columns {128 * c}\nto {128 * c + 127}", size=7.5)
    text(ax, ox + 2.5 * cell, top - 2.2, "The ID (wid.x, wid.y) of the workgroup that computes each submatrix",
         size=9)
    text(ax, ox + 2.5 * cell, top + 3 * cell + 0.8, "out, 384-by-640")
    callout(ax, "Workgroup (1, 4)\ncomputes rows 128\nto 255 and columns\n512 to 639 of out\n"
                "from the gray rows\nof a and b",
            (ox + 5 * cell, top + 1.5 * cell), (ox + 5 * cell + 4.3, top + 1.5 * cell))
    save(fig, "gemm_nt_workgroups")


@figure
def gemm_nt_invocations():
    """the submatrix of a workgroup as 32 by 32 squares of 4-by-4 elements, numbered by the invocation of each"""
    fig, ax = new_figure(36.6, 25.0)
    s = 0.62
    left, top = 7.6, 3.8
    for r in range(32):
        for c in range(32):
            if 16 * (r % 16) + c % 16 == 33:
                ax.add_patch(Rectangle((left + c * s, top + r * s), s, s, facecolor=DARK, edgecolor="none"))
    for i in range(33):
        lw = 1.4 if i in (0, 16, 32) else 0.3
        ax.plot([left + i * s] * 2, [top, top + 32 * s], color=BLACK, lw=lw)
        ax.plot([left, left + 32 * s], [top + i * s] * 2, color=BLACK, lw=lw)
    for r in range(16):
        for c in range(16):
            lid = 16 * r + c
            text(ax, left + (c + 0.5) * s, top + (r + 0.5) * s, str(lid), size=4.6,
                 color="white" if lid == 33 else BLACK)
    for i in range(32):
        text(ax, left + (i + 0.5) * s, top - 0.4, str(i % 16), size=5.5)
        text(ax, left - 0.4, top + (i + 0.5) * s, str(i % 16), size=5.5)
    text(ax, left + 16 * s, top - 1.2, "tx = lid % 16", size=9)
    text(ax, left - 1.3, top + 16 * s, "ty = lid / 16", size=9, rotation=90)
    bracket(ax, left + 0.05, left + 16 * s - 0.05, top - 2.0, "columns 0 to 63 of the submatrix")
    bracket(ax, left + 16 * s + 0.05, left + 32 * s - 0.05, top - 2.0, "columns 64 to 127")
    vertical_bracket(ax, top + 0.05, top + 16 * s - 0.05, left - 2.9, "rows\n0 to 63")
    vertical_bracket(ax, top + 16 * s + 0.05, top + 32 * s - 0.05, left - 2.9, "rows\n64 to 127")
    right = left + 32 * s + 1.0
    text(ax, right, top + 8 * s, "Each square is a 4-by-4\nsubmatrix. The number in a\nsquare is the lid of the\n"
                                 "invocation that computes it.\nThe other three quarters\nrepeat the numbers of\n"
                                 "the top left quarter.", size=9, ha="left")
    callout(ax, "Invocation 33 computes\nthe four dark squares:\n64 elements",
            (left + 17.5 * s, top + 18.5 * s), (right + 4.2, top + 24 * s))
    save(fig, "gemm_nt_invocations")


@figure
def gemm_nt_loads():
    """the 128 rows and 32 columns of a chunk of a, in 4-by-4 submatrices numbered by the invocation that loads them"""
    fig, ax = new_figure(27, 10.6)
    left, top, w, h = 6.8, 2.2, 2.1, 0.95
    groups = [0, 1, 2, 3, 4, 5, None, 31]
    for c in range(8):
        text(ax, left + (c + 0.5) * w, top - 0.75, f"columns\n{4 * c} to {4 * c + 3}", size=7.5)
    for i, g in enumerate(groups):
        y = top + i * h
        if g is None:
            for c in range(8):
                text(ax, left + (c + 0.5) * w, y + 0.5 * h, "...", size=8)
            text(ax, left - 0.3, y + 0.5 * h, "...", size=8, ha="right")
            continue
        text(ax, left - 0.3, y + 0.5 * h, f"rows {4 * g} to {4 * g + 3}", size=7.5, ha="right")
        for c in range(8):
            lid = 8 * g + c
            box(ax, left + c * w, y, w, h, str(lid), fill=DARK if lid == 33 else "white", size=8.5,
                color="white" if lid == 33 else BLACK)
    save(fig, "gemm_nt_loads")


@figure
def gemm_nt_a_tile():
    """a_tile: one row per column of the chunk, 32 vec4s of the workgroup's 128 rows of a and one vec4 of padding"""
    fig, ax = new_figure(29, 14.0)
    left, top, w, h = 5.0, 2.6, 2.1, 0.85
    vec4s = [0, 1, 2, 3, 4, None, 18, None, 31, 32]
    rows = [0, 1, 2, 3, 4, 5, 6, 7, None, 31]
    for c, v in enumerate(vec4s):
        if v is None:
            label = "..."
        elif v == 32:
            label = "vec4 32\npadding"
        else:
            label = f"vec4 {v}\nrows\n{4 * v} to {4 * v + 3}"
        text(ax, left + (c + 0.5) * w, top - 0.95, label, size=7)
    for r, row in enumerate(rows):
        y = top + r * h
        text(ax, left - 0.3, y + 0.5 * h, "..." if row is None else f"column {row}", size=7.5, ha="right")
        for c, v in enumerate(vec4s):
            if row is None or v is None:
                text(ax, left + (c + 0.5) * w, y + 0.5 * h, "...", size=8)
                continue
            if v in (2, 18):
                fill = DARK
            elif v == 4 and 4 <= row <= 7:
                fill = GRAY
            else:
                fill = LIGHT if v == 32 else "white"
            box(ax, left + c * w, y, w, h, fill=fill)
    legend(ax, left, top + len(rows) * h + 1.0, DARK, "read by invocation 33, one row in each step")
    legend(ax, left, top + len(rows) * h + 2.1, GRAY, "stored by invocation 33: its 4-by-4 submatrix of rows 16 "
                                                       "to 19 and columns 4 to 7")
    save(fig, "gemm_nt_a_tile")


@figure
def gemm_nt_splits():
    """the columns of a and b in three splits, the partial product of each split, and their sum"""
    fig, ax = new_figure(30, 13.0)
    left, top, scale = 4.0, 1.8, 20.0 / 1000
    shades = ["white", LIGHT, GRAY]
    starts, widths = [0, 352, 704], [352, 352, 296]
    centers = []
    for s, (start, width) in enumerate(zip(starts, widths)):
        x = left + start * scale
        box(ax, x, top, width * scale, 2.0, f"split {s}: columns {start} to {start + width - 1}", fill=shades[s],
            size=8.5)
        centers.append(x + width * scale / 2)
    text(ax, left + 10.0, top - 0.75, "a, 256-by-1000, and b, 256-by-1000, split the same way", size=9)
    for s, x in enumerate(centers):
        box(ax, x - 2.4, top + 4.0, 4.8, 1.9, f"out[{s}]\nwid.z = {s}", fill=shades[s], size=8.5)
        arrow(ax, (x, top + 2.0), (x, top + 4.0))
        arrow(ax, (x, top + 5.9), (left + 10.0, top + 8.0))
    text(ax, left + 21.0, top + 4.95, "partial products,\neach 256-by-256", size=8.5, ha="left")
    box(ax, left + 7.6, top + 8.0, 4.8, 1.9, "result", size=9, lw=1.4)
    text(ax, left + 13.0, top + 8.95, "gemm_nt_reduce adds\nout[0] + out[1] + out[2]", size=8.5, ha="left")
    save(fig, "gemm_nt_splits")


# GEMMNN, Gram and the includes


@figure
def gemm_nn_invocations():
    """the 32 rows and 512 columns of out of a workgroup of gemm_nn, and the lane that computes each 8-by-4 box"""
    fig, ax = new_figure(33, 12.6)
    left, top, w, h = 7.4, 2.6, 2.2, 1.7
    vec4s = [0, 1, 2, None, 63, 64, 65, 66, None, 127]
    for c, v in enumerate(vec4s):
        label = "..." if v is None else f"columns\n{4 * v} to {4 * v + 3}"
        text(ax, left + (c + 0.5) * w, top - 0.75, label, size=7)
    for s in range(4):
        y = top + s * h
        text(ax, left - 0.3, y + 0.5 * h, f"subgroup {s}\nrows {8 * s} to {8 * s + 7}", size=7.5, ha="right")
        for c, v in enumerate(vec4s):
            if v is None:
                text(ax, left + (c + 0.5) * w, y + 0.5 * h, "...", size=8)
                continue
            lane = v % 64
            dark = s == 2 and lane == 1
            box(ax, left + c * w, y, w, h, f"lane {lane}", fill=DARK if dark else "white", size=8,
                color="white" if dark else BLACK)
    text(ax, left + 5 * w, top + 4 * h + 0.9, "Each box is 8 rows and 4 columns of out. The label is the lane of the "
                                              "invocation of the subgroup that computes it.", size=8.5)
    text(ax, left + 5 * w, top + 4 * h + 1.8, "Lane 1 of subgroup 2 computes the two dark boxes: 64 elements.",
         size=8.5)
    save(fig, "gemm_nn_invocations")


@figure
def gemm_nn_chunk():
    """a chunk of b in workgroup memory, and the values of a that one subgroup reads for it"""
    fig, ax = new_figure(35, 11.4)
    s, top = 0.75, 2.2
    for r in range(8):
        for c in range(8):
            box(ax, 1.4 + c * s, top + r * s, s, s, fill=GRAY, lw=0.6)
    text(ax, 1.4 + 4 * s, top - 0.7, "a: rows 16 to 23,\ncolumns k to k + 7", size=8)
    text(ax, 1.4 + 4 * s, top + 8 * s + 1.0, "the same values for all\ninvocations of subgroup 2", size=8)
    left, w, h = 12.2, 2.0, 0.75
    vec4s = [0, 1, 2, None, 63, 64, 65, 66, None, 127]
    for c, v in enumerate(vec4s):
        label = "..." if v is None else f"vec4\n{v}"
        text(ax, left + (c + 0.5) * w, top - 0.75, label, size=7.5)
    for r in range(8):
        y = top + r * h
        text(ax, left - 0.3, y + 0.5 * h, f"row k + {r}", size=7.5, ha="right")
        for c, v in enumerate(vec4s):
            if v is None:
                text(ax, left + (c + 0.5) * w, y + 0.5 * h, "...", size=8)
                continue
            box(ax, left + c * w, y, w, h, fill=DARK if v in (1, 65) else "white", lw=0.8)
    text(ax, left + 5 * w, top + 8 * h + 0.8, "b_tile: rows k to k + 7 of b, 512 columns as 128 vec4s", size=8.5)
    legend(ax, left, top + 8 * h + 1.9, DARK, "read by the invocations of lane 1, one row in each step")
    save(fig, "gemm_nn_chunk")


@figure
def gram_submatrices():
    """the 8-by-8 submatrices of a 40-by-40 Gram matrix, numbered by the invocation that computes them"""
    fig, ax = new_figure(30, 13.6)
    left, top, cell = 5.6, 2.2, 2.0
    lid = 0
    numbers = {}
    for ti in range(5):
        for tj in range(ti, 5):
            numbers[(ti, tj)] = lid
            lid += 1
    for r in range(5):
        text(ax, left - 0.3, top + (r + 0.5) * cell, f"rows\n{8 * r} to {8 * r + 7}", size=7.5, ha="right")
        text(ax, left + (r + 0.5) * cell, top - 0.75, f"columns\n{8 * r} to {8 * r + 7}", size=7.5)
        for c in range(5):
            mine = (r, c) in ((1, 3), (3, 1))
            if r <= c:
                label, fill = str(numbers[(r, c)]), DARK if mine else "white"
            else:
                label, fill = f"copy\nof {numbers[(c, r)]}", DARK if mine else LIGHT
            box(ax, left + c * cell, top + r * cell, cell, cell, label, fill=fill, size=9 if r <= c else 7.5,
                color="white" if mine else BLACK)
    right = left + 5 * cell + 1.0
    for i, line in enumerate(["A number is the lid of the invocation", "that computes the submatrix. The",
                              "submatrices below the diagonal are", "written as transposed copies of the",
                              "submatrices above it.", "", "Invocation 7 computes the dark",
                              "submatrix above the diagonal and", "writes its copy."]):
        text(ax, right, top + 0.6 + 0.75 * i, line, size=8.5, ha="left")
    save(fig, "gram_submatrices")


@figure
def gram_x_tile():
    """the slots of x_tile for 40 rows, and the slots that invocation 7 reads"""
    fig, ax = new_figure(29, 13.4)
    left, top, w, h = 6.6, 2.0, 2.6, 0.85
    columns = ["column 0", "column 1", "...", "column 31", "padding"]
    for c, label in enumerate(columns):
        text(ax, left + (c + 0.5) * w, top - 0.5, label, size=7.5)
    for s in range(10):
        t, half = s % 5, s // 5
        y = top + s * h
        text(ax, left - 0.3, y + 0.5 * h, f"slot {s}: rows {8 * t + 4 * half} to {8 * t + 4 * half + 3}", size=7.5,
             ha="right")
        read = s in (1, 6, 3, 8)
        for c, label in enumerate(columns):
            if label == "...":
                text(ax, left + (c + 0.5) * w, y + 0.5 * h, "...", size=8)
                continue
            fill = LIGHT if label == "padding" else (DARK if read else "white")
            box(ax, left + c * w, y, w, h, fill=fill, lw=0.8)
    legend(ax, left, top + 10 * h + 1.0, DARK, "read by invocation 7: rows 8 to 15 and 24 to 31")
    save(fig, "gram_x_tile")


@figure
def reduction_tree():
    """workgroup_sum of 8 invocations: each step halves the number of invocations that add"""
    fig, ax = new_figure(32, 15.4)
    top, h, gap = 1.8, 1.25, 0.25
    xs = [1.0, 9.0, 17.0, 25.0]
    w = 5.4
    labels = [[f"v{i}".translate(SUBSCRIPTS) for i in range(8)],
              ["v₀ + v₄", "v₁ + v₅", "v₂ + v₆", "v₃ + v₇"],
              ["(v₀ + v₄) +\n(v₂ + v₆)", "(v₁ + v₅) +\n(v₃ + v₇)"],
              ["the sum, which\nevery invocation reads"]]
    titles = ["each invocation lid\nstores its value", "stride 4: invocations\n0 to 3 add",
              "stride 2: invocations\n0 and 1 add", "stride 1: invocation\n0 adds"]
    for step, (x, column) in enumerate(zip(xs, labels)):
        text(ax, x + w / 2, top - 0.9, titles[step], size=8)
        for i, label in enumerate(column):
            y = top + i * (h + gap)
            box(ax, x, y, w, h, label, size=8.5 if step < 2 else 7.5)
            text(ax, x - 0.15, y + h / 2, str(i), size=7, ha="right")
            if step > 0:
                stride = len(column)
                for source in (i, i + stride):
                    sy = top + source * (h + gap) + h / 2
                    arrow(ax, (xs[step - 1] + w, sy), (x, y + h / 2))
    for step in range(3):
        bx = xs[step] + w + 1.3
        ax.plot([bx, bx], [top - 0.3, top + 8 * (h + gap)], color=BLACK, lw=0.8, linestyle=":")
    text(ax, 16.0, top + 8 * (h + gap) + 0.6, "The number left of a box is its index in reduction_scratch. A "
                                              "workgroupBarrier separates the steps (dotted lines).", size=8.5)
    save(fig, "reduction_tree")


# Data on the GPU


def strip(ax, x: float, y: float, labels: list[str], width: float, height: float, fills: list[str] | None = None,
          size: float = 8):
    """boxes side by side, "..." labels as text without a box"""
    for i, label in enumerate(labels):
        if label == "...":
            text(ax, x + (i + 0.5) * width, y + height / 2, "...", size=9)
            continue
        box(ax, x + i * width, y, width, height, label, fill=fills[i] if fills else "white", size=size)


@figure
def movie_frame_tiles():
    """the rows of a frame cut into tiles of 16 pixels"""
    fig, ax = new_figure(33.6, 7.2)
    left, top, px, h = 4.0, 1.8, 0.36, 1.2
    tile = 16 * px
    for r in range(3):
        y = top + r * h
        text(ax, left - 0.3, y + h / 2, f"row {r}", size=8.5, ha="right")
        for t in range(3):
            x = left + t * tile
            fill = GRAY if (r, t) == (0, 1) else "white"
            ax.add_patch(Rectangle((x, y), tile, h, facecolor=fill, edgecolor=BLACK, lw=1.4))
            for i in range(1, 16):
                ax.plot([x + i * px] * 2, [y, y + h], color=BLACK, lw=0.3)
        text(ax, left + 3 * tile + 0.7, y + h / 2, "...", size=9)
    for t in range(3):
        text(ax, left + (t + 0.5) * tile, top - 0.55, f"pixels {16 * t} to {16 * t + 15}", size=8)
    text(ax, left + 1.5 * tile, top + 3 * h + 0.45, "...", size=9)
    for i, line in enumerate(["Each box is a tile: 16 adjacent", "pixels of one row of a frame.",
                              "The gray tile is row 0, pixels 16 to 31."]):
        text(ax, left + 3 * tile + 2.0, top + 0.4 + 0.75 * i, line, size=8.5, ha="left")
    save(fig, "movie_frame_tiles")


@figure
def movie_tiles_buffer():
    """the buffer of the movie: one tile after the other, each tile in all frames"""
    fig, ax = new_figure(29, 8.6)
    left, top, w, h = 7.0, 1.4, 3.6, 1.0
    lines = [("row 0, pixels 0 to 15", "white"), ("row 0, pixels 16 to 31", GRAY), ("...", None),
             ("row 1, pixels 0 to 15", "white")]
    frames = ["frame 0", "frame 1", "frame 2", "...", "frame T − 1"]
    for i, (label, fill) in enumerate(lines):
        y = top + i * (h + 0.35)
        text(ax, left - 0.3, y + h / 2, label, size=8, ha="right")
        if fill is None:
            for c in range(5):
                text(ax, left + (c + 0.5) * w, y + h / 2, "...", size=9)
            continue
        strip(ax, left, y, frames, w, h, [fill] * 5)
    bracket(ax, left + 0.05, left + w - 0.05, top - 0.1, "16 pixels: 8 words, 32 bytes")
    text(ax, left + 2.5 * w, top + 4 * (h + 0.35) + 0.4, "The buffer continues from the end of a line to the start of "
                                                         "the next line.", size=8.5)
    save(fig, "movie_tiles_buffer")


@figure
def movie_tile_words():
    """the 16 int16 values of a tile in one frame, two in each 32-bit word"""
    fig, ax = new_figure(32, 8.2)
    left, top, w, h = 2.0, 2.2, 3.4, 1.2
    for word in range(8):
        x = left + word * w
        box(ax, x, top, w / 2, h, f"pixel {2 * word}", size=7.5)
        box(ax, x + w / 2, top, w / 2, h, f"pixel {2 * word + 1}", size=7.5)
        ax.add_patch(Rectangle((x, top), w, h, facecolor="none", edgecolor=BLACK, lw=1.6))
        text(ax, x + w / 2, top + h + 0.45, f"word {word}", size=8)
    callout(ax, "first 16 bits", (left + w / 4, top), (left + w / 4 + 0.6, 0.6), size=8)
    callout(ax, "second 16 bits", (left + 3 * w / 4, top), (left + 3 * w / 4 + 3.4, 0.6), size=8)
    y = top + h + 1.6
    for f in range(4):
        box(ax, left + f * 2 * w, y, 2 * w, 1.0, f"the tile in frame t + {f}: 32 bytes" if f else
            "the tile in frame t: 32 bytes", fill=GRAY if f == 0 else "white", size=8)
    bracket(ax, left + 0.05, left + 8 * w - 0.05, y + 1.15, "4 frames of a tile: 128 bytes, one cache line", below=True)
    save(fig, "movie_tile_words")


@figure
def movie_tile_reads():
    """the two ways in which the compression kernels read a tile of the movie"""
    fig, ax = new_figure(32, 9.6)
    left, w, h, px = 2.0, 5.6, 1.0, 5.6 / 16
    text(ax, left, 0.6, "pixel_statistics and block_sketch: one invocation per pixel", size=9, ha="left")
    y = 1.4
    for f, label in enumerate(["frame 0", "frame 1", "frame 2", "...", "frame T − 1"]):
        x = left + f * w
        if label == "...":
            text(ax, x + w / 2, y + h / 2, "...", size=9)
            continue
        ax.add_patch(Rectangle((x, y), w, h, facecolor=DARK if f == 0 else "white", edgecolor=BLACK, lw=1.2))
        for i in range(16):
            if f == 0:
                text(ax, x + (i + 0.5) * px, y + h / 2, str(i), size=5.5, color="white")
            if i:
                ax.plot([x + i * px] * 2, [y, y + h], color=BLACK, lw=0.3)
        text(ax, x + w / 2, y + h + 0.4, label, size=8)
    text(ax, left, y + h + 1.3, "In each step, the 16 invocations of the tile read its 16 pixels in one frame, 32 "
                                "consecutive bytes, and the next step reads the next frame.", size=8.5, ha="left")
    text(ax, left, 5.4, "block_projection: one invocation per frame", size=9, ha="left")
    y = 6.2
    for f, label in enumerate(["frame 0", "frame 1", "frame 2", "...", "frame 255"]):
        x = left + f * w
        if label == "...":
            text(ax, x + w / 2, y + h / 2, "...", size=9)
            continue
        box(ax, x, y, w, h, f"invocation {f if label != 'frame 255' else 255}", fill=DARK, size=8, color="white")
        text(ax, x + w / 2, y + h + 0.4, label, size=8)
    text(ax, left, y + h + 1.3, "Invocation f reads the tile in frame f, so adjacent invocations read adjacent "
                                "32 bytes of the buffer.", size=8.5, ha="left")
    save(fig, "movie_tile_reads")


@figure
def cells_and_blocks():
    """the four blocks of 2-by-2 cells that contain cell (1, 1)"""
    fig, ax = new_figure(34, 9.4)
    s, top = 2.0, 1.2
    for b, (br, bc) in enumerate([(0, 0), (0, 1), (1, 0), (1, 1)]):
        left = 1.0 + b * 8.4
        for r in range(3):
            for c in range(3):
                inside = br <= r <= br + 1 and bc <= c <= bc + 1
                fill = DARK if (r, c) == (1, 1) else (GRAY if inside else "white")
                box(ax, left + c * s, top + r * s, s, s, f"({r}, {c})", fill=fill, size=8,
                    color="white" if (r, c) == (1, 1) else BLACK)
        ax.add_patch(Rectangle((left + bc * s, top + br * s), 2 * s, 2 * s, facecolor="none", edgecolor=BLACK, lw=2.4))
        text(ax, left + 1.5 * s, top + 3 * s + 0.6, f"block at cell ({br}, {bc})", size=9)
    text(ax, 17.0, top + 3 * s + 1.6, "Each box is a cell of 16-by-16 pixels. The thick outline is a block of 32-by-32 "
                                      "pixels, and cell (1, 1), dark, lies in all four blocks.", size=8.5)
    save(fig, "cells_and_blocks")


@figure
def cell_tile():
    """the tile of cell (1, 1): the values of its pixels at its 80 columns of U, stored column by column"""
    fig, ax = new_figure(35, 11.2)
    left, top, w, h = 5.4, 2.6, 0.9, 0.75
    groups = ["(0, 0)", "(0, 1)", "(1, 0)", "(1, 1)"]
    cols = ["1", "2", "...", "20"]
    for g, name in enumerate(groups):
        x0 = left + g * 4 * w
        for c, label in enumerate(cols):
            text(ax, x0 + (c + 0.5) * w, top - 0.4, label, size=7)
        bracket(ax, x0 + 0.05, x0 + 4 * w - 0.05, top - 0.8, f"block at cell {name}", size=7.5)
    rows = ["pixel 0", "pixel 1", "pixel 2", "...", "pixel 255"]
    for r, label in enumerate(rows):
        y = top + r * h
        text(ax, left - 0.3, y + h / 2, label, size=7.5, ha="right")
        for c in range(16):
            x = left + c * w
            if label == "..." or c % 4 == 2:
                text(ax, x + w / 2, y + h / 2, "...", size=7)
                continue
            box(ax, x, y, w, h, fill=GRAY if c == 0 else "white", lw=0.6)
    for bar_x in (left - 0.12, left + 16 * w + 0.12):
        ax.plot([bar_x] * 2, [top - 0.1, top + 5 * h + 0.1], color=BLACK, lw=1.4)
    text(ax, left + 8 * w, top + 5 * h + 0.7, "the tile of cell (1, 1): 256 rows, 80 columns. The gray column "
                                              "is column 1 of the block at cell (0, 0).", size=8.5)
    by = top + 5 * h + 2.2
    text(ax, 1.0, by - 0.6, "tiles, the buffer of the tiles of all cells:", size=8.5, ha="left")
    strip(ax, 1.0, by, ["...", "tile column 0\nof cell (1, 1)", "tile column 1", "tile column 2", "...",
                        "tile column 79", "tile column 0\nof cell (1, 2)", "..."], 4.1, 1.3,
          [None, GRAY, "white", "white", None, "white", "white", None], size=7.5)
    bracket(ax, 1.0 + 4.1 + 0.05, 1.0 + 2 * 4.1 - 0.05, by + 1.45, "256 values: the pixels of the cell", below=True,
            size=7.5)
    save(fig, "cell_tile")


@figure
def tile_column_vec4s():
    """the 64 vec4s of a tile column: the pixels of the cell row by row, 4 horizontally adjacent pixels per vec4"""
    fig, ax = new_figure(28, 12.4)
    left, top, s = 5.0, 1.8, 0.62
    for r in range(16):
        text(ax, left - 0.3, top + (r + 0.5) * s, f"row {r}", size=6.5, ha="right")
        for g in range(4):
            n = 4 * r + g
            x = left + 4 * g * s
            box(ax, x, top + r * s, 4 * s, s, str(n), fill=DARK if n == 5 else "white", size=7,
                color="white" if n == 5 else BLACK, lw=1.0)
            for i in range(1, 4):
                ax.plot([x + i * s] * 2, [top + (r + 1) * s - 0.08, top + (r + 1) * s], color=BLACK, lw=0.4)
    for c in range(0, 16, 4):
        text(ax, left + (c + 2) * s, top - 0.6, f"columns\n{c} to {c + 3}", size=6.5)
    right = left + 16 * s + 1.0
    for i, line in enumerate(["A tile column holds the 256 pixels", "of the cell row by row. The number",
                              "in a box is the index of the vec4", "that holds its 4 pixels.", "",
                              "vec4 5, dark, holds row 1,", "columns 4 to 7."]):
        text(ax, right, top + 0.6 + 0.75 * i, line, size=8.5, ha="left")
    save(fig, "tile_column_vec4s")


@figure
def signal_supports():
    """the supports of the three signals of the example, in row 0 of a frame"""
    fig, ax = new_figure(32, 6.4)
    left, top, px, h = 5.4, 1.4, 0.8, 0.8
    supports = {0: [5, 6, 9], 1: [6, 7], 2: [20, 21, 22, 23]}
    for p in range(32):
        text(ax, left + (p + 0.5) * px, top - 0.35, str(p), size=6)
    for s, pixels in supports.items():
        y = top + s * h
        text(ax, left - 0.3, y + h / 2, f"signal {s}", size=8, ha="right")
        for p in range(32):
            box(ax, left + p * px, y, px, h, fill=DARK if p in pixels else "white", lw=0.5)
    y = top + 3 * h + 0.2
    bracket(ax, left + 0.05, left + 16 * px - 0.05, y, "cell (0, 0)", below=True)
    bracket(ax, left + 16 * px + 0.05, left + 32 * px - 0.05, y, "cell (0, 1)", below=True)
    text(ax, left + 16 * px, y + 1.6, "Pixels 0 to 31 of row 0. The dark pixels are the support of each signal.",
         size=8.5)
    save(fig, "signal_supports")


@figure
def signal_entries():
    """the entries of A signal by signal, and the same entries pixel by pixel"""
    fig, ax = new_figure(33, 10.2)
    left, w, h = 5.4, 3.0, 1.1
    shade = {0: "white", 1: LIGHT, 2: GRAY}
    entries = [(0, 5), (0, 6), (0, 9), (1, 6), (1, 7), (2, 20), (2, 21), (2, 22), (2, 23)]
    y = 1.6
    text(ax, left - 0.3, y + h / 2, "a_pixels", size=8, ha="right")
    for e, (s, p) in enumerate(entries):
        box(ax, left + e * w, y, w, h, f"entry {e}:\npixel {p}", fill=shade[s], size=7.5)
    for s, (first, count) in enumerate([(0, 3), (3, 2), (5, 4)]):
        bracket(ax, left + first * w + 0.05, left + (first + count) * w - 0.05, y + h + 0.15,
                f"signal {s}, from a_ptr[{s}] = {first}", below=True, size=7.5)
    y = 5.6
    text(ax, left - 0.3, y + h / 2, "pixel_entries", size=8, ha="right")
    by_pixel = sorted(range(9), key=lambda e: (entries[e][1], e))
    for i, e in enumerate(by_pixel):
        s, p = entries[e]
        box(ax, left + i * w, y, w, h, f"pixel {p}:\nentry {e}", fill=shade[s], size=7.5)
    text(ax, left + 4.5 * w, y + h + 0.6, "pixel_signals holds the signal of each of these entries: "
                                          "0, 0, 1, 1, 0, 2, 2, 2, 2", size=8)
    for s in range(3):
        legend(ax, left + s * 9.0, 9.2, shade[s], f"an entry of signal {s}")
    save(fig, "signal_entries")


@figure
def signal_pairs():
    """the pairs of signals and blocks, and where the values of each pair start"""
    fig, ax = new_figure(32, 5.8)
    left, w, h = 1.0, 7.5, 1.3
    shade = [GRAY if s == 2 else (LIGHT if s == 1 else "white") for s in (0, 1, 2, 2)]
    pairs = ["pair 0: signal 0,\nblock at cell (0, 0)", "pair 1: signal 1,\nblock at cell (0, 0)",
             "pair 2: signal 2,\nblock at cell (0, 0)", "pair 3: signal 2,\nblock at cell (0, 1)"]
    strip(ax, left, 0.8, pairs, w, h, shade, size=8)
    strip(ax, left, 0.8 + h + 0.5, ["values 0 to 19", "values 20 to 39", "values 40 to 59", "values 60 to 79"],
          w, 1.0, shade, size=8)
    for i in range(4):
        arrow(ax, (left + (i + 0.5) * w, 0.8 + h), (left + (i + 0.5) * w, 0.8 + h + 0.5))
    text(ax, left + 2 * w, 0.8 + h + 2.2, "pair_value_offsets: 0, 20, 40 and 60, for blocks of 20 columns", size=8.5)
    save(fig, "signal_pairs")


@figure
def cell_spmm_tiles():
    """phi_tile in workgroup memory and the tile columns of a cell, and what invocation 5 multiplies"""
    fig, ax = new_figure(35, 9.6)
    top, h = 2.4, 0.85
    rows = ["column 0 of the cell", "column 1 of the cell", "column 2 of the cell", "...", "the last column"]
    left, w = 6.0, 3.6
    text(ax, left + w, top - 1.3, "phi_tile in workgroup memory", size=8.5)
    for c, label in enumerate(["columns 8x\nto 8x + 3", "columns 8x + 4\nto 8x + 7"]):
        text(ax, left + (c + 0.5) * w, top - 0.5, label, size=7)
    for r, label in enumerate(rows):
        y = top + r * h
        text(ax, left - 0.3, y + h / 2, label, size=7.5, ha="right")
        if label == "...":
            text(ax, left + w, y + h / 2, "...", size=9)
            continue
        strip(ax, left, y, ["", ""], w, h, [GRAY, GRAY])
    tl, tw = 17.4, 2.2
    text(ax, tl + 3.5 * tw, top - 1.3, "the tile columns of the cell in tiles", size=8.5)
    vec4s = ["vec4 0", "...", "vec4 5", "...", "vec4 63"]
    for c, label in enumerate(vec4s):
        text(ax, tl + (c + 0.5) * tw, top - 0.5, label, size=7)
    for r, label in enumerate(["tile column 0", "tile column 1", "tile column 2", "...", "the last one"]):
        y = top + r * h
        text(ax, tl - 0.3, y + h / 2, label, size=7.5, ha="right")
        if label == "...":
            text(ax, tl + 2.5 * tw, y + h / 2, "...", size=9)
            continue
        for c, v in enumerate(vec4s):
            if v == "...":
                text(ax, tl + (c + 0.5) * tw, y + h / 2, "...", size=8)
                continue
            box(ax, tl + c * tw, y, tw, h, fill=DARK if v == "vec4 5" else "white", lw=0.8)
    legend(ax, left - 4.8, top + 5 * h + 1.0, GRAY, "copied from phi by the workgroup, two vec4s for each column of U "
                                                    "of the cell")
    legend(ax, left - 4.8, top + 5 * h + 2.0, DARK, "read by invocation 5: its 4 pixels in each tile column")
    save(fig, "cell_spmm_tiles")


@figure
def cell_spmm_t_sums():
    """the 80 tile columns and 64 columns j of a pass of a workgroup of cell_spmm_t, and the 20 sums of an invocation"""
    fig, ax = new_figure(30, 19.4)
    left, top, s = 6.0, 2.4, 0.2
    cg, jg = 2, 1
    for i in range(81):
        ax.plot([left, left + 64 * s], [top + i * s] * 2, color=GRAY, lw=0.2)
    for i in range(65):
        ax.plot([left + i * s] * 2, [top, top + 80 * s], color=GRAY, lw=0.2)
    for r in range(80):
        for c in range(64):
            if r % 16 == cg and c % 16 == jg:
                ax.add_patch(Rectangle((left + c * s, top + r * s), s, s, facecolor=DARK, edgecolor="none"))
    for i in range(0, 81, 16):
        ax.plot([left, left + 64 * s], [top + i * s] * 2, color=BLACK, lw=1.0)
    for i in range(0, 65, 16):
        ax.plot([left + i * s] * 2, [top, top + 80 * s], color=BLACK, lw=1.0)
    for m in range(5):
        text(ax, left - 0.3, top + (16 * m + 8) * s, f"tile columns\n{16 * m} to {16 * m + 15}", size=7, ha="right")
    for n in range(4):
        text(ax, left + (16 * n + 8) * s, top - 0.6, f"columns j\n{16 * n} to {16 * n + 15}", size=7)
    right = left + 64 * s + 1.0
    for i, line in enumerate(["A small square is one sum: the dot product", "of a tile column of the pass and the",
                              "pixels of a column j. Invocation lid has", "cg = lid / 16 and jg = lid % 16, and",
                              "computes the 20 sums of tile columns", "cg + 16 m and columns j jg + 16 n.", "",
                              "The dark squares are the sums of", "invocation 33: cg = 2, jg = 1."]):
        text(ax, right, top + 0.6 + 0.75 * i, line, size=8.5, ha="left")
    save(fig, "cell_spmm_t_sums")


@figure
def cell_spmm_t_staging():
    """staged_x and staged_tiles of cell_spmm_t, and the rows that invocation 33 reads"""
    fig, ax = new_figure(34, 13.6)
    top, h, w = 2.2, 0.72, 1.9
    panels = [
        (5.6, "staged_x: the chunk's 16 pixels of the workgroup's 64 columns j",
         ["column j 0", "column j 1", "column j 2", "...", "column j 17", "...", "column j 33", "...", "column j 49",
          "...", "column j 63"], (1, 17, 33, 49), ["pixels\n0 to 3", "pixels\n4 to 7", "pixels\n8 to 11",
                                                   "pixels\n12 to 15", "padding"]),
        (22.4, "staged_tiles: the chunk's 16 pixels of the 80 tile columns of the pass",
         ["tile column 0", "tile column 1", "tile column 2", "...", "tile column 18", "...", "tile column 34", "...",
          "tile column 50", "...", "tile column 66", "...", "tile column 79"], (2, 18, 34, 50, 66),
         ["pixels\n0 to 3", "pixels\n4 to 7", "pixels\n8 to 11", "pixels\n12 to 15"]),
    ]
    for left, title, rows, read, cols in panels:
        text(ax, left + len(cols) * w / 2, top - 1.6, title, size=8)
        for c, label in enumerate(cols):
            text(ax, left + (c + 0.5) * w, top - 0.55, label, size=6.5)
        for r, label in enumerate(rows):
            y = top + r * h
            text(ax, left - 0.3, y + h / 2, label, size=7, ha="right")
            if label == "...":
                for c in range(len(cols)):
                    text(ax, left + (c + 0.5) * w, y + h / 2, "...", size=7)
                continue
            number = int(label.split()[-1])
            for c, col in enumerate(cols):
                fill = LIGHT if col == "padding" else (DARK if number in read else "white")
                box(ax, left + c * w, y, w, h, fill=fill, lw=0.7)
    legend(ax, 3.0, top + 13 * h + 0.8, DARK, "read by invocation 33 (cg = 2, jg = 1) for the chunk")
    save(fig, "cell_spmm_t_staging")


@figure
def cell_gram_submatrices():
    """the 4-by-4 submatrices of the matrix of a cell of 12 columns, numbered by the invocation that computes them"""
    fig, ax = new_figure(29, 8.8)
    left, top, cell = 5.6, 2.0, 2.0
    numbers = {(0, 0): 0, (0, 1): 1, (0, 2): 2, (1, 1): 3, (1, 2): 4, (2, 2): 5}
    for r in range(3):
        text(ax, left - 0.3, top + (r + 0.5) * cell, f"rows\n{4 * r} to {4 * r + 3}", size=7.5, ha="right")
        text(ax, left + (r + 0.5) * cell, top - 0.75, f"columns\n{4 * r} to {4 * r + 3}", size=7.5)
        for c in range(3):
            mine = (r, c) in ((0, 1), (1, 0))
            if r <= c:
                label, fill = str(numbers[(r, c)]), DARK if mine else "white"
            else:
                label, fill = f"copy\nof {numbers[(c, r)]}", DARK if mine else LIGHT
            box(ax, left + c * cell, top + r * cell, cell, cell, label, fill=fill, size=9 if r <= c else 7.5,
                color="white" if mine else BLACK)
    right = left + 3 * cell + 1.0
    for i, line in enumerate(["A number is the lid of the invocation that", "computes the submatrix, without the",
                              "groups of the text. With symmetric, the", "submatrices below the diagonal are",
                              "transposed copies.", "", "Invocation 1 computes the dark submatrix",
                              "above the diagonal and writes its copy."]):
        text(ax, right, top + 0.4 + 0.75 * i, line, size=8.5, ha="left")
    save(fig, "cell_gram_submatrices")


# Motion correction


def flow(ax, x: float, top: float, width: float, steps: list[tuple[str, str]], height: float = 1.5,
         gap: float = 0.8):
    """a column of boxes connected by arrows, from top down; returns the bottom of the last box"""
    y = top
    for i, (label, kind) in enumerate(steps):
        if i:
            arrow(ax, (x + width / 2, y - gap), (x + width / 2, y))
        node(ax, x, y, width, height, label, kind)
        y += height + gap
    return y - gap


@figure
def bicubic_taps():
    """the 16 pixels of the raw frame that the bicubic interpolation at x - s(x) weights"""
    fig, ax = new_figure(25, 10.4)
    left, top, s = 2.0, 1.0, 1.2
    for r in range(7):
        for c in range(7):
            tap = 1 <= r <= 4 and 1 <= c <= 4
            box(ax, left + c * s, top + r * s, s, s, fill=GRAY if tap else "white", lw=0.6)
    px, py = left + 2.35 * s, top + 2.6 * s
    ax.add_patch(Circle((px, py), 0.18, facecolor=BLACK, edgecolor=BLACK))
    ax.add_patch(Rectangle((left + 2 * s, top + 2 * s), s, s, facecolor="none", edgecolor=BLACK, lw=2.0))
    callout(ax, "x − s(x)", (px + 0.1, py + 0.1), (left + 7 * s + 3.2, top + 3.3 * s), size=8.5)
    callout(ax, "the pixel ⌊x − s(x)⌋", (left + 3 * s, top + 2.05 * s), (left + 7 * s + 3.2, top + 0.8 * s), size=8.5)
    for i, line in enumerate(["The gray pixels are the 4-by-4", "pixels of the raw frame that the",
                              "bicubic interpolation weights", "with κ(δ₁ − α) κ(δ₂ − β)."]):
        text(ax, left + 7 * s + 1.0, top + 5.0 * s + 0.75 * i, line, size=8.5, ha="left")
    save(fig, "bicubic_taps")


@figure
def fft_line_halves():
    """the two lines of workgroup memory of apply_rigid_shifts, and the halves that the stages of an FFT alternate"""
    fig, ax = new_figure(30, 9.0)
    left, top, w, h = 5.0, 1.6, 9.0, 1.1
    for k in range(2):
        y = top + k * (h + 0.6)
        text(ax, left - 0.3, y + h / 2, f"line {k}", size=8.5, ha="right")
        box(ax, left, y, w, h, "values 0 to max_length − 1", fill=GRAY, size=8)
        box(ax, left + w, y, w, h, "values max_length to 2 max_length − 1", fill=GRAY, size=8)
    y = top + 2 * h + 1.6
    labels = ["stage 1 reads the first half\nand writes the second",
              "stage 2 reads the second half\nand writes the first",
              "stage 3 reads the first half\nand writes the second"]
    for i, label in enumerate(labels):
        yy = y + i * 1.6
        if i % 2 == 0:
            arrow(ax, (left + w / 2, yy), (left + 1.5 * w, yy))
        else:
            arrow(ax, (left + 1.5 * w, yy), (left + w / 2, yy))
        text(ax, left + 2 * w + 0.6, yy, label, size=7.5, ha="left")
    save(fig, "fft_line_halves")


@figure
def shift_workgroups():
    """the two columns that a workgroup of shift_columns shifts, and the two rows of a workgroup of shift_rows"""
    fig, ax = new_figure(37.6, 10.4)
    cols = ["0", "1", "...", "2x", "2x + 1", "...", "width − 1"]
    rows = ["0", "1", "...", "2y", "2y + 1", "...", "height − 1"]
    w, h = 1.9, 0.9
    for panel, (left, title) in enumerate([(3.6, "shift_columns: workgroup (x, t)"),
                                          (22.6, "shift_rows: workgroup (y, t)")]):
        top = 2.2
        text(ax, left + 3.5 * w, top - 1.5, title, size=9)
        for c, label in enumerate(cols):
            text(ax, left + (c + 0.5) * w, top - 0.45, label, size=7)
        for r, rlabel in enumerate(rows):
            y = top + r * h
            text(ax, left - 0.25, y + h / 2, rlabel, size=7, ha="right")
            for c, clabel in enumerate(cols):
                if "..." in (rlabel, clabel):
                    text(ax, left + (c + 0.5) * w, y + h / 2, "...", size=7)
                    continue
                gray = clabel in ("2x", "2x + 1") if panel == 0 else rlabel in ("2y", "2y + 1")
                box(ax, left + c * w, y, w, h, fill=GRAY if gray else "white", lw=0.6)
        text(ax, left + 3.5 * w, top + 7 * h + 0.6, "the gray pixels of frame t" if panel == 0 else
             "the gray pixels of frame t of window_rows", size=8)
    save(fig, "shift_workgroups")


@figure
def shift_steps():
    """the steps of a workgroup of shift_columns and of a workgroup of shift_rows"""
    fig, ax = new_figure(34, 18.0)
    text(ax, 8.4, 0.6, "shift_columns, 128 invocations", size=9)
    flow(ax, 1.4, 1.4, 14.0, [
        ("raw: frame t of the chunk", "buffer"),
        ("columns 2x and 2x + 1 of the window as the real and\n"
         "imaginary parts of one complex column, in line 0", "kernel"),
        ("the FFT of line 0, by the 128 invocations", "kernel"),
        ("the FFTs of the two columns, separated and\nmultiplied by the ramp of s1, in lines 0 and 1", "kernel"),
        ("the inverse FFTs, 64 invocations per line", "kernel"),
        ("window_rows: columns 2x and 2x + 1 of frame t", "buffer"),
    ])
    text(ax, 25.4, 0.6, "shift_rows, 256 invocations", size=9)
    flow(ax, 18.4, 1.4, 14.0, [
        ("window_rows: rows 2y and 2y + 1 of frame t", "buffer"),
        ("rows 2y and 2y + 1 of the window, in lines 0 and 1", "kernel"),
        ("the FFTs of the two lines, 128 invocations per line", "kernel"),
        ("times the ramp of s2: the Hermitian part of row 2y\nplus i times that of row 2y + 1, in line 0", "kernel"),
        ("the inverse FFT of line 0, by the 256 invocations", "kernel"),
        ("out: row 2y from the real parts, row 2y + 1\nfrom the imaginary parts, int16 in tiles", "buffer"),
    ])
    flow_legend(ax, 1.4, 16.8, {"kernel": "a step of the workgroup, in workgroup memory", "buffer": "a buffer"})
    save(fig, "shift_steps")


@figure
def motion_correction_flow():
    """the chunks of 64 frames from the raw movie to the outputs"""
    fig, ax = new_figure(24, 17.6)
    flow(ax, 2.0, 0.6, 15.0, [
        ("64 raw frames of registration.input_movie", "cpu"),
        ("raw: two int16 values per u32", "buffer"),
        ("shift_columns: FFT, ramp of s1, inverse FFT", "kernel"),
        ("window_rows: complex values", "buffer"),
        ("shift_rows: FFT, ramp of s2, inverse FFT, real part, int16", "kernel"),
        ("the outputs: int16 in tiles, one buffer\nfor each group of rows of blocks", "buffer"),
    ], gap=1.0)
    text(ax, 9.7, 2.65, "queue.write_buffer", size=8, ha="left", family="monospace")
    flow_legend(ax, 1.0, 16.6, {"kernel": "a kernel", "buffer": "a buffer", "cpu": "data on the CPU"})
    save(fig, "motion_correction_flow")


# Compression


@figure
def maximin_segments():
    """the segments of a trace, the halos that the workgroup of segment 1 reads, and the envelope that it writes"""
    fig, ax = new_figure(32, 8.4)
    left, seg, h = 4.6, 7.0, 1.2
    halo = 2.2
    for row, (y, label) in enumerate([(1.8, "trace n"), (5.0, "envelope")]):
        text(ax, left - 0.3, y + h / 2, label, size=8.5, ha="right")
        for s in range(3):
            x = left + s * seg
            fill = DARK if s == 1 else "white"
            box(ax, x, y, seg, h, f"segment {s}", fill=fill, size=8.5, color="white" if s == 1 else BLACK)
        text(ax, left + 3 * seg + 0.8, y + h / 2, "...", size=9)
        if row == 0:
            for x in (left + seg - halo, left + 2 * seg):
                ax.add_patch(Rectangle((x, y), halo, h, facecolor=GRAY, edgecolor=BLACK, lw=1.0))
            bracket(ax, left + seg - halo + 0.05, left + seg - 0.05, y - 0.1, "halo", size=7.5)
            bracket(ax, left + 2 * seg + 0.05, left + 2 * seg + halo - 0.05, y - 0.1, "halo", size=7.5)
            text(ax, left + seg - halo / 2, y + h / 2, "end of\nsegment 0", size=6.5)
            text(ax, left + 2 * seg + halo / 2, y + h / 2, "start of\nsegment 2", size=6.5)
    arrow(ax, (left + 1.5 * seg, 1.8 + h), (left + 1.5 * seg, 5.0))
    text(ax, left + 1.5 * seg + 0.3, 3.9, "workgroup (1, n)", size=8, ha="left")
    text(ax, left + 1.5 * seg, 7.4, "A halo is 2 half_window + radius frames. The workgroup reads the gray and "
                                    "dark frames of the trace and writes the dark frames of the envelope.", size=8)
    save(fig, "maximin_segments")


@figure
def maximin_stages():
    """the stages of a workgroup of maximin in workgroup memory"""
    fig, ax = new_figure(22, 16.0)
    flow(ax, 2.0, 0.6, 15.0, [
        ("trace: the segment and its halos", "buffer"),
        ("a: the values", "kernel"),
        ("b: smoothed by the Gaussian", "kernel"),
        ("a: padded with reflection at the ends of the trace", "kernel"),
        ("the rolling minimum: doublings between a and b", "kernel"),
        ("the rolling maximum: doublings between a and b", "kernel"),
        ("envelope: the segment", "buffer"),
    ], height=1.3, gap=0.75)
    flow_legend(ax, 1.0, 15.2, {"kernel": "a stage in workgroup memory", "buffer": "a buffer"})
    save(fig, "maximin_stages")


@figure
def rolling_min_doublings():
    """after doubling d, position q holds the minimum of the 2^(d + 1) values from q; two runs cover a window"""
    fig, ax = new_figure(32, 10.0)
    left, w, h = 5.6, 1.5, 0.75
    for i in range(14):
        box(ax, left + i * w, 1.0, w, h, "q" if i == 0 else f"q + {i}", size=7)
    text(ax, left - 0.3, 1.0 + h / 2, "array", size=8, ha="right")
    for d, length in enumerate([2, 4, 8]):
        y = 2.4 + d * 1.1
        text(ax, left - 0.3, y + h / 2, f"doubling {d}", size=8, ha="right")
        box(ax, left, y, length * w, h, fill=GRAY)
        text(ax, left + length * w + 0.4, y + h / 2, f"position q holds the minimum of the {length} values from q",
             size=8, ha="left")
    y = 6.2
    text(ax, left - 0.3, y + h / 2, "window", size=8, ha="right")
    box(ax, left, y, 11 * w, h, "11 values from q", size=7.5)
    box(ax, left, y + h + 0.25, 8 * w, h, "position q after doubling 2", fill=GRAY, size=7.5)
    box(ax, left + 3 * w, y + 2 * h + 0.5, 8 * w, h, "position q + 3 after doubling 2", fill=GRAY, size=7.5)
    text(ax, left + 11 * w + 0.4, y + 1.5 * h + 0.25,
         "The minimum over the window is\nthe minimum of these two values.", size=8, ha="left")
    save(fig, "rolling_min_doublings")


@figure
def block_sketch_workgroups():
    """the 1,024 pixels of a block of 32-by-32 pixels and the 4 workgroups of block_sketch that compute them"""
    fig, ax = new_figure(25, 11.6)
    left, top, s = 2.0, 1.0, 0.3
    for band in range(4):
        y = top + band * 8 * s
        fill = GRAY if band == 1 else "white"
        ax.add_patch(Rectangle((left, y), 32 * s, 8 * s, facecolor=fill, edgecolor=BLACK, lw=1.4))
        for i in range(1, 32):
            ax.plot([left + i * s] * 2, [y, y + 8 * s], color=BLACK, lw=0.2)
        for i in range(1, 8):
            ax.plot([left, left + 32 * s], [y + i * s] * 2, color=BLACK, lw=0.2)
        text(ax, left + 32 * s + 0.6, y + 4 * s, f"workgroup {band} of the block: rows {8 * band} to {8 * band + 7},\n"
                                                 f"pixels {256 * band} to {256 * band + 255}", size=8, ha="left")
    text(ax, left + 16 * s, top + 32 * s + 0.6, "the pixels of a block, one invocation per pixel", size=8.5)
    save(fig, "block_sketch_workgroups")


@figure
def block_projection_reads():
    """the tiles of a block in their frames, what a workgroup of block_projection reads, and what invocation 1 reads"""
    fig, ax = new_figure(33, 10.6)
    left, top, w, h = 8.0, 1.8, 3.0, 0.85
    frames = ["frame 0", "frame 1", "frame 2", "...", "frame 255", "frames 256\nto T − 1"]
    for c, label in enumerate(frames):
        text(ax, left + (c + 0.5) * w, top - 0.55, label, size=7.5)
    lines = ["block row 0, left tile", "block row 0, right tile", "block row 1, left tile", "...",
             "block row 31, right tile"]
    for r, label in enumerate(lines):
        y = top + r * h
        text(ax, left - 0.3, y + h / 2, label, size=7.5, ha="right")
        for c, frame in enumerate(frames):
            if "..." in (label, frame):
                text(ax, left + (c + 0.5) * w, y + h / 2, "...", size=8)
                continue
            fill = DARK if frame == "frame 1" else (GRAY if c < 5 else "white")
            box(ax, left + c * w, y, w, h, fill=fill, lw=0.7)
    legend(ax, 2.0, top + 5 * h + 1.0, GRAY, "read by workgroup (b, 0): frames 0 to 255 of block b")
    legend(ax, 2.0, top + 5 * h + 2.0, DARK, "read by invocation 1: frame 1")
    text(ax, 2.0, top + 5 * h + 3.0,
         "Each box is the 16 pixels of a tile in one frame. The lines are far apart in memory.", size=8, ha="left")
    save(fig, "block_projection_reads")


@figure
def compression_stages():
    """the four GPU stages of the decomposition of a batch of blocks and the work on the CPU between them"""
    fig, ax = new_figure(28, 23.3)
    flow(ax, 2.0, 0.6, 22.0, [
        ("stage 1: normal writes Ω, block_sketch computes S₁ = XΩ", "kernel"),
        ("the QR decomposition of S₁", "cpu"),
        ("stage 2: block_projection computes P₁ = QᵀX,\n"
         "cell_gram its Gram matrix P₁P₁ᵀ, row_sums the sums of its rows", "kernel"),
        ("the SVD of P₁ from its Gram matrix, the PCA of the projection", "cpu"),
        ("stage 3: rows_combination computes D, block_sketch S₂ = XDᵀ", "kernel"),
        ("the SVD of S₂ gives O, the SVD of M = OᵀS₂,\nthe spatial components O U_M", "cpu"),
        ("stage 4: rows_combination computes the temporal components,\nrow_roughness their roughness", "kernel"),
        ("the roughness statistics and the selection", "cpu"),
    ], height=1.8, gap=0.9)
    flow_legend(ax, 2.0, 22.5, {"kernel": "a stage of kernels on the GPU", "cpu": "work on the CPU"})
    save(fig, "compression_stages")


@figure
def global_filter_flow():
    """the kernels of the global signal filter and the factorizations on the CPU between them"""
    fig, ax = new_figure(26, 28.0)
    flow(ax, 2.0, 0.6, 20.0, [
        ("V", "buffer"),
        ("gemm_nt: VΩ", "kernel"),
        ("cell_spmm: the transpose of UVΩ", "kernel"),
        ("the QR decomposition: Q", "cpu"),
        ("cell_spmm_t and col_reduce: UᵀQ", "kernel"),
        ("transpose: the transposes of UᵀQ and of V", "kernel"),
        ("gemm_nt: B, in splits of 256 columns of U", "kernel"),
        ("the SVD of B: G, s and R", "cpu"),
        ("cell_spmm_t and col_reduce: U_projᵀ G diag(s)", "kernel"),
        ("row_sums and rows_combination: V″", "kernel"),
        ("the filtered V", "buffer"),
    ], height=1.4, gap=1.0)
    flow_legend(ax, 1.0, 27.2, {"kernel": "a kernel", "buffer": "a buffer", "cpu": "work on the CPU"})
    save(fig, "global_filter_flow")


@figure
def highpass_flow():
    """the kernels of the spatial highpass filter, batch by batch"""
    fig, ax = new_figure(30, 23.4)
    x, w = 2.0, 18.0
    bottom = flow(ax, x, 0.6, w, [
        ("V", "buffer"),
        ("gather_columns: the batch's columns of V", "kernel"),
        ("cell_spmm: the frames UV of the batch", "kernel"),
        ("blur_rows: rescale the frames and blur their rows", "kernel"),
        ("highpass: blur the columns, f", "kernel"),
        ("cell_spmm_t and col_reduce: U_projᵀ f", "kernel"),
        ("transpose: rows of the transpose of V′", "kernel"),
        ("after the last batch: transpose, row_sums\nand rows_combination: V″", "kernel"),
        ("the filtered V", "buffer"),
    ], height=1.4, gap=1.0)
    # the loop from the transpose back to gather_columns for the next batch
    y_transpose = 0.6 + 6 * 2.4 + 0.7
    y_gather = 0.6 + 1 * 2.4 + 0.7
    ax.plot([x + w, x + w + 2.5, x + w + 2.5], [y_transpose, y_transpose, y_gather], color=BLACK, lw=1.0)
    arrow(ax, (x + w + 2.5, y_gather), (x + w, y_gather))
    text(ax, x + w + 2.8, (y_transpose + y_gather) / 2, "the next\nbatch", size=8, ha="left")
    flow_legend(ax, 1.0, bottom + 1.4, {"kernel": "a kernel", "buffer": "a buffer"})
    save(fig, "highpass_flow")


# Initialization


@figure
def local_correlation_bands():
    """the bands of a frame, one row of cells each, and the last row of band 0 that band 1 needs"""
    fig, ax = new_figure(27.4, 13.2)
    left, top, s = 7.6, 1.8, 1.9
    cells = ["cell 0", "cell 1", "cell 2", "...", "cell 31"]
    for c, label in enumerate(cells):
        text(ax, left + (c + 0.5) * s, top - 0.5, label, size=7.5)
    for band in range(5):
        y = top + band * s
        if band == 4:
            text(ax, left - 0.3, y + s / 2, "...", size=9, ha="right")
            for c in range(5):
                text(ax, left + (c + 0.5) * s, y + s / 2, "...", size=9)
            continue
        text(ax, left - 0.3, y + s / 2, f"band {band}: rows\n{16 * band} to {16 * band + 15}", size=7.5, ha="right")
        for c, label in enumerate(cells):
            if label == "...":
                text(ax, left + (c + 0.5) * s, y + s / 2, "...", size=9)
                continue
            box(ax, left + c * s, y, s, s, fill=GRAY if band == 1 else "white", lw=0.8)
    # row 15 of the frame, the last row of pixels of band 0
    for c, label in enumerate(cells):
        if label != "...":
            ax.add_patch(Rectangle((left + c * s, top + s - s / 16), s, s / 16, facecolor=BLACK, edgecolor="none"))
    right = left + 5 * s
    callout(ax, "row 15, the last row of band 0", (right, top + s - s / 32), (right + 5.4, top + 0.2), size=8.5)
    callout(ax, "a cell of 16-by-16 pixels", (right, top + 2.5 * s), (right + 5.4, top + 2.5 * s), size=8.5)
    for i, line in enumerate(["traces holds the residual traces of the gray band, and",
                              "carry_traces those of the dark row above it."]):
        text(ax, left, top + 5 * s + 0.7 + 0.75 * i, line, size=8.5, ha="left")
    save(fig, "local_correlation_bands")


@figure
def residual_traces_pixels():
    """the 256 pixels of a cell, numbered by the invocation of residual_traces that computes them"""
    fig, ax = new_figure(24.6, 13.4)
    left, top, s = 4.0, 1.6, 0.66
    for c in range(16):
        text(ax, left + (c + 0.5) * s, top - 0.4, str(c), size=6.5)
    for r in range(16):
        text(ax, left - 0.3, top + (r + 0.5) * s, f"row {r}", size=6.5, ha="right")
        for c in range(16):
            lid = 16 * (r % 8) + c
            mine = lid == 1
            box(ax, left + c * s, top + r * s, s, s, str(lid), fill=DARK if mine else "white", size=5.2,
                color="white" if mine else BLACK, lw=0.4)
    ax.add_patch(Rectangle((left, top), 16 * s, 16 * s, facecolor="none", edgecolor=BLACK, lw=1.4))
    ax.plot([left, left + 16 * s], [top + 8 * s] * 2, color=BLACK, lw=1.4)
    right = left + 16 * s + 1.0
    for i, line in enumerate(["A number is the lid of the invocation", "that computes the pixel. Rows 8 to 15",
                              "repeat the numbers of rows 0 to 7, so", "each invocation computes two pixels,",
                              "8 rows apart.", "", "Invocation 1 computes the two dark", "pixels."]):
        text(ax, right, top + 0.6 + 0.75 * i, line, size=8.5, ha="left")
    save(fig, "residual_traces_pixels")


@figure
def residual_traces_v_chunk():
    """v_chunk in workgroup memory and the tile columns of the cell, and what invocation 1 reads"""
    fig, ax = new_figure(35.0, 10.4)
    top, h = 2.6, 0.85
    rows = ["column 0 of the cell", "column 1 of the cell", "column 2 of the cell", "...", "the last column"]
    left, w = 6.0, 1.1
    text(ax, left + 4 * w, top - 1.6, "v_chunk in workgroup memory", size=8.5)
    bracket(ax, left + 0.05, left + 8 * w - 0.05, top - 0.35, "frames 32f to 32f + 31", size=7)
    for r, label in enumerate(rows):
        y = top + r * h
        text(ax, left - 0.3, y + h / 2, label, size=7.5, ha="right")
        if label == "...":
            text(ax, left + 4 * w, y + h / 2, "...", size=9)
            continue
        strip(ax, left, y, [""] * 8, w, h, [GRAY] * 8)
    tl, tw = 20.4, 2.2
    text(ax, tl + 3 * tw, top - 1.6, "the tile columns of the cell in tiles", size=8.5)
    pixels = ["pixel 0", "pixel 1", "...", "pixel 129", "...", "pixel 255"]
    for c, label in enumerate(pixels):
        text(ax, tl + (c + 0.5) * tw, top - 0.5, label, size=7)
    for r, label in enumerate(["tile column 0", "tile column 1", "tile column 2", "...", "the last one"]):
        y = top + r * h
        text(ax, tl - 0.3, y + h / 2, label, size=7.5, ha="right")
        if label == "...":
            text(ax, tl + 3 * tw, y + h / 2, "...", size=9)
            continue
        for c, pixel in enumerate(pixels):
            if pixel == "...":
                text(ax, tl + (c + 0.5) * tw, y + h / 2, "...", size=8)
                continue
            box(ax, tl + c * tw, y, tw, h, fill=DARK if pixel in ("pixel 1", "pixel 129") else "white", lw=0.8)
    legend(ax, 1.4, top + 5 * h + 1.0, GRAY, "copied from V − q₀q₁ by the workgroup: 8 vec4s of frames for "
                                             "each column of U of the cell")
    legend(ax, 1.4, top + 5 * h + 2.0, DARK, "read by invocation 1: its two pixels in each tile column")
    save(fig, "residual_traces_v_chunk")


@figure
def trace_statistics_slots():
    """the slots of the invocations of trace_statistics for a trace of 4,096 frames: vec4 lid + 128 j in slot j"""
    fig, ax = new_figure(30, 7.6)
    left, top, w, h = 4.4, 1.8, 3.6, 1.15
    invocations = [0, 1, 2, None, 127]
    slots = [0, 1, None, 7]
    for c, lid in enumerate(invocations):
        text(ax, left + (c + 0.5) * w, top - 0.5, "..." if lid is None else f"invocation {lid}", size=7.5)
    for r, j in enumerate(slots):
        y = top + r * h
        text(ax, left - 0.3, y + h / 2, "..." if j is None else f"slot {j}", size=7.5, ha="right")
        for c, lid in enumerate(invocations):
            if j is None or lid is None:
                text(ax, left + (c + 0.5) * w, y + h / 2, "...", size=8)
                continue
            v = lid + 128 * j
            mine = lid == 0
            box(ax, left + c * w, y, w, h, f"frames\n{4 * v} to {4 * v + 3}", fill=DARK if mine else "white",
                size=7, color="white" if mine else BLACK)
    right = left + 5 * w + 0.8
    for i, line in enumerate(["Each box is a vec4 of", "4 frames. Invocation lid", "holds vec4 lid + 128 j",
                              "in slot j.", "", "Invocation 0 holds", "the dark vec4s."]):
        text(ax, right, top + 0.4 + 0.75 * i, line, size=8.5, ha="left")
    save(fig, "trace_statistics_slots")


@figure
def neighbor_pairs():
    """the 8 neighbors of pixel x and the pixel that stores the sum of each of them with x"""
    fig, ax = new_figure(24.6, 10.6)
    left, top, s = 2.0, 1.4, 2.6
    cells = {
        (0, 0): ("x − w − 1", "at x:\nup left"), (0, 1): ("x − w", "at x:\nup"),
        (0, 2): ("x − w + 1", "at x:\nup right"),
        (1, 0): ("x − 1", "at x:\nleft"), (1, 2): ("x + 1", "at x + 1:\nleft"),
        (2, 0): ("x + w − 1", "at x + w − 1:\nup right"), (2, 1): ("x + w", "at x + w:\nup"),
        (2, 2): ("x + w + 1", "at x + w + 1:\nup left"),
    }
    for r in range(3):
        for c in range(3):
            x, y = left + c * s, top + r * s
            if (r, c) == (1, 1):
                box(ax, x, y, s, s, "x", fill=DARK, size=11, color="white")
                continue
            pixel, stored = cells[(r, c)]
            box(ax, x, y, s, s, fill=GRAY if r == 0 or (r, c) == (1, 0) else "white", lw=1.0)
            text(ax, x + s / 2, y + 0.55, pixel, size=7.5, weight="bold")
            text(ax, x + s / 2, y + 1.6, stored, size=7)
    right = left + 3 * s + 1.2
    for i, line in enumerate(["Each box is a pixel, and w is the number of pixels in a row.",
                              "A box gives the pixel that stores the sum of the box's pixel",
                              "with x, and which of the four sums of that pixel it is.", "",
                              "neighbor_correlations computes the four sums of x with",
                              "the gray pixels. Each of the other four sums of x is a",
                              "sum of a neighbor of x, stored at that neighbor."]):
        text(ax, right, top + 0.6 + 0.75 * i, line, size=8.5, ha="left")
    save(fig, "neighbor_pairs")


@figure
def neighbor_correlations_region():
    """the region of 17-by-18 pixels in workgroup memory of a workgroup of neighbor_correlations"""
    fig, ax = new_figure(27.0, 15.0)
    left, top, s = 6.4, 2.0, 0.62
    for c in range(18):
        text(ax, left + (c + 0.5) * s, top - 0.4, str(c - 1), size=6)
    for r in range(17):
        text(ax, left - 0.3, top + (r + 0.5) * s, "row above" if r == 0 else f"row {r - 1}", size=6.5, ha="right")
        for c in range(18):
            outside = r == 0 or c in (0, 17)
            fill = LIGHT if outside else "white"
            if (r, c) == (1, 1):
                fill = DARK
            elif (r, c) in ((0, 0), (0, 1), (0, 2), (1, 0)):
                fill = GRAY
            box(ax, left + c * s, top + r * s, s, s, fill=fill, lw=0.4)
    ax.add_patch(Rectangle((left + s, top + s), 16 * s, 16 * s, facecolor="none", edgecolor=BLACK, lw=1.6))
    text(ax, left + 9 * s, top - 1.2, "columns of the cell, −1 and 16 outside it", size=8)
    right = left + 18 * s + 1.0
    for i, line in enumerate(["The thick square is the cell.", "The light pixels are the row",
                              "above the cell and the columns", "to its left and right.", "",
                              "Invocation 0 computes the", "dark pixel, row 0 and", "column 0, and reads the",
                              "gray pixels around it."]):
        text(ax, right, top + 0.6 + 0.75 * i, line, size=8.5, ha="left")
    legend(ax, left, top + 17 * s + 1.0, LIGHT, "outside the cell")
    save(fig, "neighbor_correlations_region")


@figure
def initialization_flow():
    """the kernels of initialize_signals, band by band and then for the whole frame"""
    fig, ax = new_figure(29.4, 26.0)
    x, w = 2.0, 21.0
    bottom = flow(ax, x, 0.6, w, [
        ("the signals of the last pass, without their ring term\nunless carry_background", "buffer"),
        ("subtract_ring: V − q₀q₁, with a ring term", "kernel"),
        ("for the band: residual_traces, the detrender,\ntrace_statistics, neighbor_correlations", "kernel"),
        ("neighbor_average: the local correlation image", "kernel"),
        ("local_peaks: the superpixels", "kernel"),
        ("row_sums, a_spmv, temporal HALS update,\nrow_sums, a_spmv, spatial HALS update", "kernel"),
        ("trace_products: the products of the traces\nof the superpixels of each patch", "kernel"),
        ("successive_projection for each patch", "cpu"),
        ("the signals of the last pass and the pure superpixels", "buffer"),
    ], height=1.7, gap=1.0)
    # the loop over the bands
    y_band = 0.6 + 2 * 2.7 + 0.85
    ax.plot([x + w, x + w + 2.5, x + w + 2.5], [y_band + 0.4, y_band + 0.4, y_band - 0.4], color=BLACK, lw=1.0)
    arrow(ax, (x + w + 2.5, y_band - 0.4), (x + w, y_band - 0.4))
    text(ax, x + w + 2.8, y_band, "the next\nband", size=8, ha="left")
    flow_legend(ax, 1.0, bottom + 1.4, {"kernel": "kernels", "buffer": "signals", "cpu": "work on the CPU"})
    save(fig, "initialization_flow")


# Demixing


@figure
def demix_iteration():
    """the steps of an iteration of Demixer.demix, and the outputs after the last iteration"""
    fig, ax = new_figure(30, 19.2)
    x, w = 2.0, 20.0
    flow(ax, x, 0.6, w, [
        ("_update_ring_term: the ring model (Section 6.2),\nfrom iteration ring_model_start_pt on", "kernel"),
        ("HALS.spatial_update: the footprints (Section 6.3)", "kernel"),
        ("the deletion of the signals whose footprint sums to 0", "kernel"),
        ("HALS.temporal_update: the traces (Section 6.4)", "kernel"),
        ("the deletion of the signals whose trace sums to 0", "kernel"),
        ("every update_frequency (4) iterations:\n_update_supports (Section 6.5)", "kernel"),
        ("after the last iteration: the outputs of the pass (Section 6.6)", "kernel"),
    ], height=1.6, gap=1.1)
    # the loop from the support update back to the ring model
    y_top = 0.6 + 0.8
    y_supports = 0.6 + 5 * 2.7 + 0.8
    ax.plot([x + w, x + w + 2.5, x + w + 2.5], [y_supports, y_supports, y_top], color=BLACK, lw=1.0)
    arrow(ax, (x + w + 2.5, y_top), (x + w, y_top))
    text(ax, x + w + 2.8, (y_top + y_supports) / 2, "the next\niteration", size=8, ha="left")
    save(fig, "demix_iteration")


@figure
def ring_pixels():
    """the pixels of the ring of radius 10 around a pixel: distance from it within 0.5 pixels of the radius"""
    fig, ax = new_figure(26, 13.8)
    radius, left, top, s = 10, 1.6, 1.4, 0.56
    n = 2 * radius + 1
    n_ring = 0
    for r in range(n):
        for c in range(n):
            dy, dx = r - radius, c - radius
            distance = (dx * dx + dy * dy) ** 0.5
            on_ring = radius - 0.5 <= distance <= radius + 0.5
            n_ring += on_ring
            fill = DARK if (dy, dx) == (0, 0) else (GRAY if on_ring else "white")
            box(ax, left + c * s, top + r * s, s, s, fill=fill, lw=0.3)
    ax.add_patch(Rectangle((left, top), n * s, n * s, facecolor="none", edgecolor=BLACK, lw=1.2))
    right = left + n * s + 1.0
    for i, line in enumerate(["Each square is a pixel. The dark pixel is x,", "and the gray pixels are its ring for",
                              "ring_radius 10: the pixels whose distance", "from x is between 9.5 and 10.5 pixels,",
                              f"{n_ring} pixels.", "", "(RH)ₓ is the sum of the rows of H of the", "gray pixels."]):
        text(ax, right, top + 0.6 + 0.75 * i, line, size=8.5, ha="left")
    save(fig, "ring_pixels")


@figure
def ring_model_flow():
    """the kernels of an update of the ring model and the factorizations on the CPU between them"""
    fig, ax = new_figure(24.4, 33.2)
    flow(ax, 2.0, 0.6, 20.0, [
        ("a_downsample, rows_combination and transpose: M and Mᵀ", "kernel"),
        ("normal and gemm_nt: MΩ", "kernel"),
        ("the QR decomposition of MΩ: Q", "cpu"),
        ("gemm_nt: QᵀM, gram: its Gram matrix", "kernel"),
        ("the eigendecomposition of the Gram matrix", "cpu"),
        ("gemm_nt: N, VNᵀ and CNᵀ", "kernel"),
        ("cell_spmm: the projected residual, gram: its Gram matrix", "kernel"),
        ("the eigendecomposition of the Gram matrix: W", "cpu"),
        ("cell_spmm_t, col_reduce and gemm_nt: Z", "kernel"),
        ("cell_spmm: H", "kernel"),
        ("ring and ring_weights: RH and the weights γ", "kernel"),
        ("cell_spmm_t and col_reduce: q₀", "kernel"),
        ("gemm_nt: q₁ and q₁ᵀ", "kernel"),
    ], height=1.4, gap=1.0)
    flow_legend(ax, 1.0, 32.4, {"kernel": "kernels", "cpu": "work on the CPU"})
    save(fig, "ring_model_flow")


@figure
def ring_region():
    """the rectangle of a workgroup of ring, the pixels around it that the rings reach, and the two staged rows"""
    fig, ax = new_figure(33, 13.0)
    left, top = 4.0, 1.6
    halo, rect_w, rect_h = 2.0, 12.8, 4.0
    xs = [left, left + halo, left + halo + rect_w]
    ys = [top, top + halo, top + halo + rect_h]
    widths, heights = [halo, rect_w, halo], [halo, rect_h, halo]
    for r in range(3):
        for c in range(3):
            if (r, c) == (1, 1):
                box(ax, xs[c], ys[r], widths[c], heights[r], "the rectangle of workgroup (x, y, j):\n"
                                                             "16 rows and 64 columns of pixels", size=8.5)
            else:
                box(ax, xs[c], ys[r], widths[c], heights[r], fill=LIGHT, lw=1.0)
    total_w, total_h = 2 * halo + rect_w, 2 * halo + rect_h
    bracket(ax, xs[0] + 0.05, xs[1] - 0.05, top - 0.15, "radius", size=7.5)
    bracket(ax, xs[1] + 0.05, xs[2] - 0.05, top - 0.15, "64 columns", size=7.5)
    bracket(ax, xs[2] + 0.05, xs[2] + halo - 0.05, top - 0.15, "radius", size=7.5)
    text(ax, left - 0.3, top + halo / 2, "radius\nrows", size=7.5, ha="right")
    text(ax, left - 0.3, top + halo + rect_h / 2, "16 rows", size=7.5, ha="right")
    text(ax, left - 0.3, top + halo + rect_h + halo / 2, "radius\nrows", size=7.5, ha="right")
    # row k, staged in workgroup memory
    yk = top + 0.8
    ax.add_patch(Rectangle((left, yk), total_w, 0.4, facecolor=DARK, edgecolor=BLACK, lw=0.8))
    mx, mw = left + total_w + 3.2, 7.6
    text(ax, mx, top - 0.4, "rows, in workgroup memory:\ntwo arrays of one row", size=8.5, ha="left")
    box(ax, mx, top + 0.55, mw, 0.9, "row k, for an even k", fill=DARK, size=8, color="white")
    box(ax, mx, top + 1.75, mw, 0.9, "row k + 1", size=8)
    arrow(ax, (left + total_w, yk + 0.2), (mx, top + 1.0))
    legend(ax, left, top + total_h + 1.2, LIGHT, "the pixels outside the rectangle that its rings reach, 0 outside "
                                                 "the frame")
    legend(ax, left, top + total_h + 2.2, DARK, "the row of these pixels that the workgroup stages, row k")
    save(fig, "ring_region")


@figure
def temporal_gram_reads():
    """the vec4s of c_i and of four neighbors that invocation 0 of a workgroup of temporal_gram reads"""
    fig, ax = new_figure(27.6, 9.2)
    left, top, w, h = 3.6, 1.6, 4.6, 0.95
    cols = [("frames\n0 to 3", True), ("frames\n4 to 1023", False), ("frames\n1024 to 1027", True),
            ("frames\n1028 to 2047", False), ("...", None)]
    for c, (label, _) in enumerate(cols):
        text(ax, left + (c + 0.5) * w, top - 0.6, label, size=7.5)
    rows = ["cᵢ", "cⱼ₁", "cⱼ₂", "cⱼ₃", "cⱼ₄"]
    for r, label in enumerate(rows):
        y = top + r * h
        text(ax, left - 0.3, y + h / 2, label, size=9, ha="right")
        for c, (_, dark) in enumerate(cols):
            if dark is None:
                text(ax, left + (c + 0.5) * w, y + h / 2, "...", size=8)
                continue
            box(ax, left + c * w, y, w, h, fill=DARK if dark else "white", lw=0.8)
    legend(ax, left, top + 5 * h + 1.0, DARK, "read by invocation 0: the vec4s 0, 256, 512 and so on of each row")
    text(ax, left, top + 5 * h + 2.0, "Each box is a range of frames of a row of C. The rows are far apart in memory.",
         size=8.5, ha="left")
    save(fig, "temporal_gram_reads")


@figure
def superblocks():
    """the blocks of U by the cell where they start, and the superblocks of 2-by-2 blocks"""
    fig, ax = new_figure(23.0, 11.4)
    left, top, s = 2.0, 1.6, 2.2
    for r in range(4):
        for c in range(4):
            superblock = (r // 2, c // 2)
            fill = LIGHT if (superblock[0] + superblock[1]) % 2 else "white"
            box(ax, left + c * s, top + r * s, s, s, f"block at\ncell ({r}, {c})", fill=fill, size=7.5, lw=0.6)
    for r in range(2):
        for c in range(2):
            ax.add_patch(Rectangle((left + 2 * c * s, top + 2 * r * s), 2 * s, 2 * s, facecolor="none",
                                   edgecolor=BLACK, lw=2.4))
    right = left + 4 * s + 1.0
    for i, line in enumerate(["Each box is a block of 32-by-32 pixels,", "at the cell where it starts. The thick",
                              "squares are the superblocks: superblock", "(0, 0) holds the blocks at the cells",
                              "(0, 0), (0, 1), (1, 0) and (1, 1)."]):
        text(ax, right, top + 0.6 + 0.75 * i, line, size=8.5, ha="left")
    save(fig, "superblocks")


@figure
def diff_submatrices():
    """the 20 submatrices of a work item of 40 rows of V and 8 signals, and the invocations of submatrix 1"""
    fig, ax = new_figure(29, 14.2)
    left, top, w, h = 7.0, 1.8, 3.4, 1.15
    for c in range(2):
        text(ax, left + (c + 0.5) * w, top - 0.5, f"signals {4 * c} to {4 * c + 3}", size=7.5)
    for r in range(10):
        y = top + r * h
        text(ax, left - 0.3, y + h / 2, f"rows {4 * r} to {4 * r + 3}", size=7.5, ha="right")
        for c in range(2):
            t = r + 10 * c
            mine = t == 1
            box(ax, left + c * w, y, w, h, f"submatrix {t}", fill=DARK if mine else "white", size=7.5,
                color="white" if mine else BLACK)
    vertical_bracket(ax, top + 0.05, top + 5 * h - 0.05, left - 4.0, "first\nblock")
    vertical_bracket(ax, top + 5 * h + 0.05, top + 10 * h - 0.05, left - 4.0, "second\nblock")
    right = left + 2 * w + 1.0
    for i, line in enumerate(["The rows are the 40 rows of V of the work", "item, the columns of U of its two blocks.",
                              "Each box is a submatrix of 4 rows and", "4 signals.", "",
                              "Submatrix t has 8 lanes: the invocations", "t, t + 20, t + 40, ..., t + 140.",
                              "Invocations 1, 21, ..., 141 compute the", "dark submatrix."]):
        text(ax, right, top + 0.6 + 0.75 * i, line, size=8.5, ha="left")
    save(fig, "diff_submatrices")


@figure
def v_tile_positions():
    """the rows of v_tile in quad-major order, and the vec4s that lane 0 of submatrix 1 reads in a step"""
    fig, ax = new_figure(22.6, 14.2)
    left, top, w, h = 6.4, 1.6, 1.5, 0.78
    cols = [f"vec4 {v}" for v in range(8)] + ["padding"]
    for c, label in enumerate(cols):
        text(ax, left + (c + 0.5) * w, top - 0.45, label, size=6.5)
    rows = [(0, 0), (1, 4), None, (23, 92), (24, 1), (25, 5), None, (48, 2), (49, 6), None, (72, 3), (73, 7), None]
    for r, row in enumerate(rows):
        y = top + r * h
        if row is None:
            text(ax, left - 0.3, y + h / 2, "...", size=7.5, ha="right")
            for c in range(9):
                text(ax, left + (c + 0.5) * w, y + h / 2, "...", size=7)
            continue
        position, v_row = row
        text(ax, left - 0.3, y + h / 2, f"position {position}: row {v_row}", size=7, ha="right")
        for c, label in enumerate(cols):
            if label == "padding":
                fill = LIGHT
            else:
                fill = DARK if (c == 0 and v_row in (4, 5, 6, 7)) else "white"
            box(ax, left + c * w, y, w, h, fill=fill, lw=0.6)
    legend(ax, left, top + len(rows) * h + 1.0, DARK, "read by lane 0 of submatrix 1: vec4 0 of the rows 4 to 7")
    save(fig, "v_tile_positions")


@figure
def spatial_hals_items():
    """the entries of two signals of a group in work items of 64 entries, one workgroup each"""
    fig, ax = new_figure(32, 7.0)
    left, top, scale, h = 6.0, 1.8, 0.15, 1.2
    items = [(3, 0, 63, 0), (3, 64, 127, 1), (3, 128, 150, 2)]
    text(ax, left - 0.3, top + h / 2, "signal 3", size=8, ha="right")
    for signal, first, last, wg in items:
        mine = wg == 1
        box(ax, left + first * scale, top, (last - first + 1) * scale, h,
            f"workgroup {wg}:\nentries {first} to {last}", fill=DARK if mine else "white", size=7.5,
            color="white" if mine else BLACK)
    y = top + h + 0.8
    text(ax, left - 0.3, y + h / 2, "signal 8", size=8, ha="right")
    box(ax, left, y, 41 * scale, h, "workgroup 3:\nentries 0 to 40", size=7.5)
    text(ax, left, y + h + 0.9, "A footprint of 151 pixels and one of 41 pixels: each workgroup computes up to 64 "
                                "entries, one per invocation.", size=8.5, ha="left")
    save(fig, "spatial_hals_items")


@figure
def spatial_hals_lookup():
    """the values of a pixel of cell (1, 1) in its 80 tile columns, and the values of diff that they multiply"""
    fig, ax = new_figure(34, 9.6)
    left, top, w, h = 5.6, 1.8, 6.0, 1.2
    blocks = ["(0, 0)", "(0, 1)", "(1, 0)", "(1, 1)"]
    text(ax, left - 0.3, top + h / 2, "at pixel x", size=8, ha="right")
    for b, name in enumerate(blocks):
        box(ax, left + b * w, top, w, h, f"tile columns {20 * b} to {20 * b + 19}:\nthe block at cell {name}",
            size=7.5)
    y = top + h + 2.6
    text(ax, left - 0.3, y + h / 2, "diff", size=8, ha="right")
    # the four pairs of signal i, far apart in diff
    pair_x = [left + 0.6, left + 7.4, left + 13.8, left + 19.6]
    ax.plot([left, left + 4 * w + 1.2], [y, y], color=BLACK, lw=0.6)
    ax.plot([left, left + 4 * w + 1.2], [y + h, y + h], color=BLACK, lw=0.6)
    for b, (name, x) in enumerate(zip(blocks, pair_x)):
        box(ax, x, y, 4.0, h, f"the pair of i and\nthe block at cell {name}", fill=GRAY, size=7)
        arrow(ax, (left + (b + 0.5) * w, top + h), (x + 2.0, y))
    text(ax, left + 4 * w + 1.6, y + h / 2, "...", size=9, ha="left")
    text(ax, left, y + h + 1.0, "Each pair holds 20 values, one for each column of its block, and the 20 values of "
                                "the pixel multiply them in order.", size=8.5, ha="left")
    save(fig, "spatial_hals_lookup")


@figure
def temporal_hals_w_entries():
    """the pixels of the rows of a block: the entries that a workgroup of temporal_hals_w walks and the ones it adds"""
    fig, ax = new_figure(30, 11.6)
    left, top, h = 6.2, 3.0, 1.1
    widths = [5.0, 8.0, 5.0]
    xs = [left, left + widths[0], left + widths[0] + widths[1]]
    for c, label in enumerate(["left of the block", "the block's 32 columns", "right of the block"]):
        text(ax, xs[c] + widths[c] / 2, top - 0.5, label, size=7.5)
    rows = ["first row of the block", "the rows between", "last row of the block"]
    for r, label in enumerate(rows):
        y = top + r * h
        text(ax, left - 0.3, y + h / 2, label, size=7.5, ha="right")
        for c in range(3):
            walked = (r, c) not in ((0, 0), (2, 2))
            box(ax, xs[c], y, widths[c], h, fill=GRAY if walked else "white", lw=0.8)
    ax.add_patch(Rectangle((xs[1], top), widths[1], 3 * h, facecolor="none", edgecolor=BLACK, lw=2.4))
    callout(ax, "first entry: the block's\nfirst pixel", (xs[1] + 0.1, top + 0.1), (xs[1] - 3.0, top - 1.5), size=8)
    callout(ax, "last entry: the block's\nlast pixel", (xs[2] - 0.1, top + 3 * h - 0.1),
            (xs[2] + 3.6, top + 3 * h + 1.3), size=8)
    legend(ax, left, top + 3 * h + 2.4, GRAY, "the pixels whose entries of aᵢ the workgroup walks, in pixel order")
    text(ax, left, top + 3 * h + 3.4, "An invocation adds the entries inside the thick outline and skips the others.",
         size=8.5, ha="left")
    save(fig, "temporal_hals_w_entries")


@figure
def temporal_hals_w_slabs():
    """the slabs of weights of a work item of temporal_hals_partials, and those of signal 5 and its second block"""
    fig, ax = new_figure(30, 13.4)
    left, top, w, h = 9.6, 1.8, 3.0, 0.8
    cols = ["signals\n0 to 3", "signals\n4 to 7", "signals\n8 to 11", "signals\n12 to 15"]
    for c, label in enumerate(cols):
        text(ax, left + (c + 0.5) * w, top - 0.6, label, size=7)
    rows = [("column 0 of the work item", 0), ("...", None), ("column 0 of the second block", 1),
            ("column 1 of the second block", 2), ("...", 1), ("last column of the second block", 1), ("...", None)]
    for r, (label, kind) in enumerate(rows):
        y = top + r * h
        text(ax, left - 0.3, y + h / 2, label, size=7, ha="right")
        if kind is None or (label == "..." and kind == 1):
            for c in range(4):
                text(ax, left + (c + 0.5) * w, y + h / 2, "...", size=7)
            continue
        for c in range(4):
            fill = "white"
            if c == 1 and kind == 2:
                fill = DARK
            elif c == 1 and kind == 1:
                fill = GRAY
            box(ax, left + c * w, y, w, h, fill=fill, lw=0.6)
    bracket_x = left + 4 * w + 0.3
    ax.plot([bracket_x, bracket_x + 0.25, bracket_x + 0.25, bracket_x],
            [top + 0.05, top + 0.05, top + len(rows) * h - 0.05, top + len(rows) * h - 0.05], color=BLACK, lw=0.9)
    text(ax, bracket_x + 0.6, top + len(rows) * h / 2, "the slab of signals 0 to 15:\n16 weights per column\n"
                                                       "of the work item", size=7.5, ha="left")
    y = top + len(rows) * h + 0.4
    text(ax, left - 0.3, y + h / 2, "column 0 of the work item", size=7, ha="right")
    for c, label in enumerate(["signals\n16 to 19", "signals\n20 to 23", "signals\n24 to 27", "signals\n28 to 31"]):
        box(ax, left + c * w, y, w, h, label, size=6.5, lw=0.6)
    text(ax, left + 4 * w + 0.9, y + h / 2, "the slab of signals 16 to 31", size=7.5, ha="left")
    text(ax, left + 2 * w, y + h + 0.5, "...", size=8)
    legend(ax, 1.0, y + h + 1.6, GRAY, "written by the workgroup of signal 5 and the second block: one value of "
                                       "each vec4")
    legend(ax, 1.0, y + h + 2.6, DARK, "written by its invocation 1: the weight of column 1 of the block")
    save(fig, "temporal_hals_w_slabs")


@figure
def temporal_hals_partials_reads():
    """the rows of V and the partial rows of a work item, what workgroup (1, n) and its invocation 0 read and write"""
    fig, ax = new_figure(31, 11.6)
    left, top, w, h = 8.0, 1.8, 4.6, 0.8
    cols = ["frames\n0 to 511", "frames\n512 and 513", "frames\n514 to 1023", "frames\n1024 to T − 1"]
    for c, label in enumerate(cols):
        text(ax, left + (c + 0.5) * w, top - 0.6, label, size=7.5)
    rows = ["V: column 0 of the work item", "V: column 1 of the work item", "...", "partial row 0", "...",
            "partial row 31"]
    for r, label in enumerate(rows):
        y = top + r * h + (0.4 if r >= 3 else 0)
        text(ax, left - 0.3, y + h / 2, label, size=7.5, ha="right")
        for c in range(4):
            if label == "...":
                text(ax, left + (c + 0.5) * w, y + h / 2, "...", size=7)
                continue
            fill = DARK if c == 1 else (GRAY if c == 2 else "white")
            box(ax, left + c * w, y, w, h, fill=fill, lw=0.6)
    y = top + 6 * h + 1.2
    legend(ax, 1.0, y, GRAY, "read or written by workgroup (1, n): frames 512 to 1023")
    legend(ax, 1.0, y + 1.0, DARK, "read or written by its invocation 0: frames 512 and 513 of every row")
    text(ax, 1.0, y + 2.0, "The rows of V are read, the partial rows written. The rows are far apart in memory.",
         size=8.5, ha="left")
    save(fig, "temporal_hals_partials_reads")


@figure
def temporal_hals_reads():
    """the rows that a workgroup of temporal_hals and its invocation 0 read, and the row of c_i that they write"""
    fig, ax = new_figure(31, 11.6)
    left, top, w, h = 9.0, 1.8, 4.4, 0.8
    cols = ["frames\n0 to 255", "frames\n256 to 259", "frames\n260 to 511", "frames\n512 to T − 1"]
    for c, label in enumerate(cols):
        text(ax, left + (c + 0.5) * w, top - 0.6, label, size=7.5)
    rows = ["C: row i", "C: row of a neighbor j", "...", "partial row of i and a superblock", "...",
            "ring_term: row i"]
    for r, label in enumerate(rows):
        y = top + r * h
        text(ax, left - 0.3, y + h / 2, label, size=7.5, ha="right")
        for c in range(4):
            if label == "...":
                text(ax, left + (c + 0.5) * w, y + h / 2, "...", size=7)
                continue
            fill = DARK if c == 1 else (GRAY if c == 2 else "white")
            box(ax, left + c * w, y, w, h, fill=fill, lw=0.6)
    y = top + 6 * h + 1.0
    legend(ax, 1.0, y, GRAY, "read by workgroup (1, y): frames 256 to 511, and written in row i of C")
    legend(ax, 1.0, y + 1.0, DARK, "read by its invocation 0: one vec4 of each row")
    text(ax, 1.0, y + 2.0, "The rows are far apart in memory.", size=8.5, ha="left")
    save(fig, "temporal_hals_reads")


@figure
def standardize_chunks():
    """the chunks of 1,024 frames of a trace in standardize, the vec4s of invocation 0, and chunk_sums"""
    fig, ax = new_figure(27, 10.6)
    left, top, w, h = 6.0, 1.8, 3.6, 1.1
    cols = [0, 1, None, 255]
    for c, v in enumerate(cols):
        text(ax, left + (c + 0.5) * w, top - 0.5, "..." if v is None else f"vec4 {v}", size=7.5)
    chunks = [0, 1, None]
    for r, chunk in enumerate(chunks):
        y = top + r * h
        text(ax, left - 0.3, y + h / 2, "..." if chunk is None else f"chunk {chunk}", size=7.5, ha="right")
        for c, v in enumerate(cols):
            if chunk is None or v is None:
                text(ax, left + (c + 0.5) * w, y + h / 2, "...", size=7.5)
                continue
            first = 1024 * chunk + 4 * v
            mine = v == 0
            box(ax, left + c * w, y, w, h, f"frames\n{first} to {first + 3}", fill=DARK if mine else "white",
                size=7, color="white" if mine else BLACK)
    y = top + 3 * h + 1.4
    text(ax, left - 0.3, y + 0.425, "chunk_sums", size=7.5, ha="right")
    strip(ax, left, y, ["chunk 0", "chunk 1", "...", "the last chunk"], w, 0.85, [LIGHT, LIGHT, None, LIGHT],
          size=7)
    text(ax, left + 4 * w + 0.4, y + 0.425, "in workgroup memory", size=8, ha="left")
    legend(ax, 1.0, y + h + 1.2, DARK, "read by invocation 0: vec4 0 of each chunk")
    save(fig, "standardize_chunks")


@figure
def bitmask_reads():
    """w_tile and the tile columns of a cell, and what invocation 65 of standard_image_bitmasks reads"""
    fig, ax = new_figure(35.4, 10.4)
    top, h = 2.6, 0.85
    rows = ["column 0 of the cell", "column 1 of the cell", "column 2 of the cell", "...", "the last column"]
    left, w = 6.0, 3.0
    groups = ["signals\n0 to 15", "signals\n16 to 31", "signals\n32 to 47", "signals\n48 to 63"]
    text(ax, left + 2 * w, top - 1.6, "w_tile in workgroup memory", size=8.5)
    for c, label in enumerate(groups):
        text(ax, left + (c + 0.5) * w, top - 0.55, label, size=6.5)
    for r, label in enumerate(rows):
        y = top + r * h
        text(ax, left - 0.3, y + h / 2, label, size=7.5, ha="right")
        if label == "...":
            text(ax, left + 2 * w, y + h / 2, "...", size=9)
            continue
        strip(ax, left, y, [""] * 4, w, h, [GRAY, DARK, GRAY, GRAY])
    tl, tw = 22.4, 2.0
    text(ax, tl + 2.5 * tw, top - 1.6, "the tile columns of the cell in tiles", size=8.5)
    vec4s = ["vec4 0", "vec4 1", "...", "vec4 63"]
    for c, label in enumerate(vec4s):
        text(ax, tl + (c + 0.5) * tw, top - 0.5, label, size=7)
    for r, label in enumerate(["tile column 0", "tile column 1", "tile column 2", "...", "the last one"]):
        y = top + r * h
        text(ax, tl - 0.3, y + h / 2, label, size=7.5, ha="right")
        if label == "...":
            text(ax, tl + 2 * tw, y + h / 2, "...", size=9)
            continue
        for c, v in enumerate(vec4s):
            if v == "...":
                text(ax, tl + (c + 0.5) * tw, y + h / 2, "...", size=8)
                continue
            box(ax, tl + c * tw, y, tw, h, fill=DARK if v == "vec4 1" else "white", lw=0.8)
    legend(ax, 1.4, top + 5 * h + 1.0, GRAY, "copied from w by the workgroup: the 64 signals of the workgroup for each "
                                             "column of U of the cell, 16 vec4s")
    legend(ax, 1.4, top + 5 * h + 2.0, DARK, "read by invocation 65: its 16 signals, and its 4 pixels in each tile "
                                             "column")
    save(fig, "bitmask_reads")


@figure
def bitmask_layout():
    """the words of bits of a signal, 8 for each cell, and the two rows of a cell in each word"""
    fig, ax = new_figure(32, 14.6)
    left, top, w, h = 1.6, 1.6, 5.4, 1.0
    strip(ax, left, top, ["cell 0:\nwords 0 to 7", "cell 1:\nwords 0 to 7", "cell 2:\nwords 0 to 7", "...",
                          "the last cell:\nwords 0 to 7"], w, h, ["white", GRAY, "white", None, "white"], size=7.5)
    text(ax, left, top - 0.5, "row i of the buffer bits: the words of signal i", size=8.5, ha="left")
    gl, gt, s = 7.6, top + h + 2.4, 0.5
    for r in range(16):
        word = r // 2
        for c in range(16):
            fill = LIGHT if word % 2 else "white"
            if (r, c) == (0, 0) or (r, c) == (1, 15):
                fill = DARK
            box(ax, gl + c * s, gt + r * s, s, s, fill=fill, lw=0.3)
        if r % 2 == 0:
            text(ax, gl - 0.3, gt + (r + 1) * s, f"word {word}: rows {r} and {r + 1}", size=7, ha="right")
    ax.add_patch(Rectangle((gl, gt), 16 * s, 16 * s, facecolor="none", edgecolor=BLACK, lw=1.4))
    arrow(ax, (left + 1.5 * w, top + h), (gl + 8 * s, gt))
    text(ax, gl + 8 * s, gt + 16 * s + 0.6, "cell 1: 256 pixels", size=8)
    callout(ax, "bit 0 of word 0: pixel 0", (gl + 0.5 * s, gt + 0.5 * s), (gl + 16 * s + 6.0, gt + 0.4), size=8)
    callout(ax, "bit 31 of word 0: pixel 31", (gl + 15.5 * s, gt + 1.5 * s), (gl + 16 * s + 6.0, gt + 2.0), size=8)
    save(fig, "bitmask_layout")


@figure
def merge_union_entries():
    """the union of the pixels of the 3 members of a component, and the entry of each member at each union pixel"""
    fig, ax = new_figure(25, 8.6)
    left, top, w, h = 6.0, 2.0, 3.6, 0.9
    members = ["member 0", "member 1", "member 2"]
    for c, label in enumerate(members):
        text(ax, left + (c + 0.5) * w, top - 0.5, label, size=8)
    rows = [(5, [0, None, None]), (6, [1, 3, None]), (7, [None, 4, None]), (9, [2, None, 5]), (10, [None, None, 6])]
    for r, (pixel, entries) in enumerate(rows):
        y = top + r * h
        text(ax, left - 0.3, y + h / 2, f"pixel {pixel}", size=8, ha="right")
        for c, e in enumerate(entries):
            box(ax, left + c * w, y, w, h, "none" if e is None else f"entry {e}", fill=LIGHT if e is None else "white",
                size=8)
    right = left + 3 * w + 1.0
    for i, line in enumerate(["The members have their entries", "in a_values: member 0 at pixels",
                              "5, 6 and 9, member 1 at pixels 6", "and 7, member 2 at pixels 9", "and 10.", "",
                              "A row is a pixel of the union."]):
        text(ax, right, top + 0.4 + 0.72 * i, line, size=8.5, ha="left")
    save(fig, "merge_union_entries")


@figure
def support_update_flow():
    """the methods of an update of the supports and their kernels"""
    fig, ax = new_figure(28, 25.6)
    bottom = flow(ax, 2.0, 0.6, 24.0, [
        ("set_uv_norms: gemm_nt, cell_gram, cell_quadratic_form", "kernel"),
        ("get_merge_pairs: standardize, gemm_nt, standard_image_bitmasks", "kernel"),
        ("the candidate pairs, from the dilated supports", "cpu"),
        ("get_merge_pairs: bitmask_overlaps, and the pairs to merge", "kernel"),
        ("SignalMerger.merge: rank_1_nmf_fit", "kernel"),
        ("update_residual: standardize, gemm_nt, assemble_columns, x_sub_y,\n"
         "trace_products, residual_pixels, residual_support_values", "kernel"),
        ("get_signals_to_keep, and after a deletion\nindex_select and update_residual", "cpu"),
        ("expand_masks: trace_products, residual_image_values, scatter", "kernel"),
        ("Demixer._set_signals: the new signals for HALS and FluctuatingBaseline", "cpu"),
    ], height=1.6, gap=1.0)
    flow_legend(ax, 1.0, bottom + 1.4, {"kernel": "a method that runs kernels", "cpu": "work on the CPU"})
    save(fig, "support_update_flow")


# The 1p pipeline and the viewers


@figure
def onephoton_flow():
    """the steps of the 1p pipeline, from the motion corrected movie to the results"""
    fig, ax = new_figure(30.6, 26.4)
    x, w = 2.0, 22.0
    bottom = flow(ax, x, 0.6, w, [
        ("the motion corrected movie", "cpu"),
        ("compress: the Compressor, with the compression detrender", "kernel"),
        ("filter_global_signal, rank 20", "kernel"),
        ("filter_spatial_highpass, filter_sigma 5", "kernel"),
        ("demix_filtered, pass 0: superpixels, demix without the ring model", "kernel"),
        ("demix_filtered, pass 1: superpixels on the residual, demix", "kernel"),
        ("demix_unfiltered, pass 0: custom initialization from the signals\n"
         "of the filtered passes, demix with the ring model", "kernel"),
        ("demix_unfiltered, pass 1: superpixels on the residual\nwith the ring term, demix", "kernel"),
        ("export: masknmf's DemixingResults of the last pass", "cpu"),
    ], height=1.7, gap=1.0)
    # the compression, without the filters, for the unfiltered passes
    y_compress = 0.6 + 1 * 2.7 + 0.85
    y_unfiltered = 0.6 + 6 * 2.7 + 0.85
    ax.plot([x + w, x + w + 2.5, x + w + 2.5], [y_compress, y_compress, y_unfiltered], color=BLACK, lw=1.0)
    arrow(ax, (x + w + 2.5, y_unfiltered), (x + w, y_unfiltered))
    text(ax, x + w + 2.8, (y_compress + y_unfiltered) / 2, "the\ncompression", size=8, ha="left")
    flow_legend(ax, 1.0, bottom + 1.4, {"kernel": "a method that runs kernels", "cpu": "data on the CPU"})
    save(fig, "onephoton_flow")


@figure
def demixing_frames_flow():
    """the kernels of DemixingFrames that compute frame t into three textures"""
    fig, ax = new_figure(24.4, 10.6)
    x, w = 2.0, 20.0
    bottom = flow(ax, x, 0.6, w, [
        ("ring_frame: the ring term of frame t at the columns of U", "kernel"),
        ("demixing_frames: frame t of UV, of AC and of the residual", "kernel"),
        ("three textures, shown with ImageGraphics", "buffer"),
    ], height=1.6, gap=1.0)
    flow_legend(ax, 1.0, bottom + 1.4, {"kernel": "a kernel", "buffer": "textures on the GPU"})
    save(fig, "demixing_frames_flow")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--png", type=Path, help="also write PNG previews into this directory")
    png_dir = parser.parse_args().png
    if png_dir is not None:
        png_dir.mkdir(parents=True, exist_ok=True)

    for draw in FIGURE_FUNCTIONS:
        draw()
