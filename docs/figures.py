"""
Draws the figures of docs/pipeline.md, docs/optimizations_compression.md and docs/optimizations_demixing.md, and those
of the memory of the gemm_nt examples (kernels/gemm_nt_naive.wgsl, gemm_nt_workgroup.wgsl and
gemm_nt_workgroup_register.wgsl), into docs/figures/*.svg in the style of The WebGPU Sourcebook: workgroups as boxes
with a bar of workgroup memory and circles for invocations, matrices as grids of elements between two vertical bars,
all in black and shades of gray except the colors of the memory in the figures of the gemm_nt examples.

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
def uniform_rows(sets: bool = False):
    """
    the uniform buffer of temporal_hals.wgsl with one row per group, and the dispatch that reads each row; with sets,
    in the names of docs/optimizations_demixing.md: the groups as sets of signals, and the list of the signals of all
    groups in place of the bind groups and the calls of encode
    """
    fig, ax = new_figure(34, 15.0 if sets else 13.6)
    left, cell, top, h = 4.0, 2.4, 2.2, 1.3
    words = ["start\n= 0", "count\n= 2", "", "", "", "", "", "", "start\n= 2", "count\n= 1", "", ""]
    for i, label in enumerate(words):
        box(ax, left + i * cell, top, cell, h, label, fill="white" if label else LIGHT, size=8)
        text(ax, left + (i + 0.5) * cell, top + h + 0.45, str(4 * i), size=7.5)
    text(ax, left - 0.3, top + h + 0.45, "byte", size=7.5, ha="right")
    groups = ["the group {0, 2}", "the group {1}"] if sets else ["group 0", "group 1"]
    bracket(ax, left + 0.05, left + 4 * cell - 0.05, top - 0.1, f"row 0, offset 0: {groups[0]}")
    bracket(ax, left + 8 * cell + 0.05, left + 12 * cell - 0.05, top - 0.1, f"row 1, offset 32: {groups[1]}")
    text(ax, left + 6 * cell, top - 0.55, "padding to the\noffset alignment", size=7.5)
    if sets:
        # the dispatch of each group reads its row, and its workgroups update the signals of the group, which they find
        # in the list of the signals of all groups: three positions of the list, each as wide as a row
        lt, lw = 9.8, 4 * cell
        for g, (positions, x) in enumerate([((0, 1), left), ((2,), left + 8 * cell)]):
            box(ax, x, 6.0, 4 * cell, 1.6, f"the dispatch of temporal_hals\nfor {groups[g]}", size=8.5, lw=1.4)
            arrow(ax, (x + 2 * cell, 6.0), (x + 2 * cell, top + h + 0.85))
            for p in positions:
                arrow(ax, (x + 2 * cell + 2.4 * (p - positions[0]), 7.6), (left + (p + 0.5) * lw, lt))
        for p, signal in enumerate([0, 2, 1]):
            box(ax, left + p * lw, lt, lw, h, f"signal {signal}", size=8.5)
            text(ax, left + (p + 0.5) * lw, lt + h + 0.45, str(p), size=7.5)
        text(ax, left - 0.3, lt + h / 2, "list", size=8.5, ha="right")
        text(ax, left - 0.3, lt + h + 0.45, "position", size=7.5, ha="right")
        for k, line in enumerate(["list: the signals of all groups, group after group",
                                  "start: the position of the first signal of the group in the list",
                                  "count: the number of signals of the group"]):
            text(ax, left, lt + h + 1.5 + 0.8 * k, line, size=8.5, ha="left")
    else:
        for g, (count, signals) in enumerate([(2, "signals 0 and 2"), (1, "signal 1")]):
            x = left + 8 * g * cell
            box(ax, x, 6.0, 4 * cell, 1.6, f"bind group {g}: the 16 bytes\nat offset {32 * g}", size=8.5, lw=1.2)
            arrow(ax, (x + 2 * cell, 6.0), (x + 2 * cell, top + h + 0.85))
            box(ax, x - 1.0, 9.4, 4 * cell + 2.0, 2.0, "", lw=1.4)
            text(ax, x + 2 * cell, 10.0, f"encode(encoder, nx, {count},", family="monospace", size=8.5)
            text(ax, x + 2 * cell, 10.8, f"       uniform_entry={g})", family="monospace", size=8.5)
            text(ax, x + 2 * cell, 12.2, f"group {g}: the workgroups of {signals}", size=8.5)
            arrow(ax, (x + 2 * cell, 9.4), (x + 2 * cell, 7.6))
    save(fig, "uniform_rows_sets" if sets else "uniform_rows")


@figure
def uniform_rows_sets():
    """uniform_rows in the names of docs/optimizations_demixing.md"""
    uniform_rows(sets=True)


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
    text(ax, left, 0.6, "pixel_statistics and block_sketch: each invocation loops over the frames of its pixels",
         size=9, ha="left")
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
    text(ax, left, 5.4, "block_projection: each invocation loops over the pixels of a block in two frames", size=9,
         ha="left")
    y = 6.2
    for f, label in enumerate(["frame 0", "frame 1", "frame 2", "...", "frame 255"]):
        x = left + f * w
        if label == "...":
            text(ax, x + w / 2, y + h / 2, "...", size=9)
            continue
        box(ax, x, y, w, h, f"invocation {f if label != 'frame 255' else 255}", fill=DARK, size=8, color="white")
        text(ax, x + w / 2, y + h + 0.4, label, size=8)
    text(ax, left, y + h + 1.3, "Invocation f reads the tile in frames f and f + 256, so adjacent invocations read "
                                "adjacent 32 bytes of the buffer.", size=8.5, ha="left")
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
def signal_supports(cells: tuple[str, str] = ("cell (0, 0)", "cell (0, 1)"),
                    note: str = "Pixels 0 to 31 of row 0. The dark pixels are the support of each signal.",
                    number_size: float = 6, name: str = "signal_supports", save_figure=save):
    """the supports of the three signals of the example, in row 0 of a frame"""
    fig, ax = new_figure(32, 6.4)
    left, top, px, h = 5.4, 1.4, 0.8, 0.8
    supports = {0: [5, 6, 9], 1: [6, 7], 2: [20, 21, 22, 23]}
    for p in range(32):
        text(ax, left + (p + 0.5) * px, top - 0.35, str(p), size=number_size)
    for s, pixels in supports.items():
        y = top + s * h
        text(ax, left - 0.3, y + h / 2, f"signal {s}", size=8, ha="right")
        for p in range(32):
            box(ax, left + p * px, y, px, h, fill=DARK if p in pixels else "white", lw=0.5)
    y = top + 3 * h + 0.2
    bracket(ax, left + 0.05, left + 16 * px - 0.05, y, cells[0], below=True)
    bracket(ax, left + 16 * px + 0.05, left + 32 * px - 0.05, y, cells[1], below=True)
    text(ax, left + 16 * px, y + 1.6, note, size=8.5)
    save_figure(fig, name)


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
def signal_pairs(pairs: tuple[str, ...] = ("pair 0: signal 0,\nblock at cell (0, 0)",
                                           "pair 1: signal 1,\nblock at cell (0, 0)",
                                           "pair 2: signal 2,\nblock at cell (0, 0)",
                                           "pair 3: signal 2,\nblock at cell (0, 1)"),
                 values: tuple[str, ...] = ("values 0 to 19", "values 20 to 39", "values 40 to 59", "values 60 to 79"),
                 note: str = "pair_value_offsets: 0, 20, 40 and 60, for blocks of 20 columns",
                 name: str = "signal_pairs", save_figure=save):
    """the pairs of signals and blocks, and where the values of each pair start"""
    fig, ax = new_figure(32, 5.8)
    left, w, h = 1.0, 7.5, 1.3
    shade = [GRAY if s == 2 else (LIGHT if s == 1 else "white") for s in (0, 1, 2, 2)]
    strip(ax, left, 0.8, pairs, w, h, shade, size=8)
    strip(ax, left, 0.8 + h + 0.5, values, w, 1.0, shade, size=8)
    for i in range(4):
        arrow(ax, (left + (i + 0.5) * w, 0.8 + h), (left + (i + 0.5) * w, 0.8 + h + 0.5))
    text(ax, left + 2 * w, 0.8 + h + 2.2, note, size=8.5)
    save_figure(fig, name)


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
def motion_correction_overview():
    """the template and the shifts of the raw movie, and the motion correction reads of the compression"""
    fig, ax = new_figure(38, 21.5)
    left, right, width = 1.0, 20.0, 17.0
    text(ax, left + width / 2, 0.7, "RigidMotionCorrector or PiecewiseRigidMotionCorrector", size=9)
    bottom = flow(ax, left, 1.6, width, [
        ("the raw movie: frames of 8-bit\nor 16-bit integers", "cpu"),
        ("compute_template: the template\n(Section 3.2)", "kernel"),
        ("motion_correct: the shifts of the frames\nor of their patches (Sections 3.3 and 3.4)", "kernel"),
        ("masknmf's registration array:\nthe raw movie and its shifts", "cpu"),
    ], height=1.9, gap=1.0)
    text(ax, right + width / 2, 0.7, "MotionCorrection", size=9)
    flow(ax, right, 1.6, width, [
        ("correct: a motion correction read\nof the raw movie (Section 3.6)", "kernel"),
        ("raw: the rows of the read\nof a chunk of frames", "buffer"),
        ("apply_rigid_shifts or apply_pwrigid_shifts\n(Section 3.5)", "kernel"),
        ("rows: the corrected rows in int16", "buffer"),
        ("tile_frames", "kernel"),
        ("the row groups of the compression in\ntiles (Sections 2.1 and 4)", "buffer"),
    ], height=1.9, gap=1.0)
    # from the registration array to the first step of MotionCorrection
    y = bottom - 0.95
    ax.plot([left + width, (left + width + right) / 2, (left + width + right) / 2], [y, y, 2.55], color=BLACK, lw=1.0)
    arrow(ax, ((left + width + right) / 2, 2.55), (right, 2.55))
    flow_legend(ax, 1.0, 20.6, {"kernel": "a kernel or a method that runs kernels", "buffer": "a buffer",
                                "cpu": "data on the CPU"})
    save(fig, "motion_correction_overview")


@figure
def padded_frame():
    """a frame of 509 rows of 510 pixels in the FFT window of 512 by 512 pixels"""
    fig, ax = new_figure(34, 14.6)
    left, top, frame_w, frame_h, pad = 7.0, 2.2, 13.0, 9.0, 1.3
    box(ax, left, top, frame_w, frame_h, "the frame:\n509 rows of 510 pixels", size=9)
    box(ax, left, top + frame_h, frame_w, pad, fill=GRAY, lw=1.0)
    box(ax, left + frame_w, top, pad, frame_h, fill=GRAY, lw=1.0)
    box(ax, left + frame_w, top + frame_h, pad, pad, fill=DARK, lw=1.0)
    bracket(ax, left, left + frame_w + pad, top - 0.5, "512 columns, next_fast_len(510)")
    vertical_bracket(ax, top, top + frame_h + pad, left - 0.5, "512 rows,\nnext_fast_len(509)")
    x_text = left + frame_w + pad + 3.0
    callout(ax, "columns 510 and 511: copies of column 509", (left + frame_w + pad / 2, top + 2.0),
            (x_text, top + 1.0), size=8.5, ha="left")
    callout(ax, "rows 509 to 511: copies of row 508", (left + frame_w * 0.4, top + frame_h + pad / 2),
            (left + 1.0, top + frame_h + pad + 1.4), size=8.5, ha="left")
    callout(ax, "copies of pixel (508, 509)", (left + frame_w + pad / 2, top + frame_h + pad / 2),
            (x_text, top + frame_h - 2.0), size=8.5, ha="left")
    save(fig, "padded_frame")


@figure
def template_iterations():
    """masknmf's first template and the iterations that compute_template runs on it"""
    fig, ax = new_figure(40, 25.4)
    left, width = 3.0, 19.0
    flow(ax, left, 0.6, width, [
        ("frames 0 to 499 of the raw movie", "cpu"),
        ("pixel_median: the median of each pixel", "kernel"),
        ("template", "buffer"),
    ], height=1.5, gap=1.0)
    # one iteration, num_iterations times
    top = 8.6
    bottom = top + 5 * 1.9 + 4 * 0.9
    ax.add_patch(FancyBboxPatch((left - 0.8, top - 0.9), width + 1.6, bottom - top + 1.8,
                                boxstyle="round,pad=0,rounding_size=0.6", facecolor=LIGHT, edgecolor=BLACK, lw=0.9,
                                linestyle="--", zorder=0))
    text(ax, left + width + 1.2, top - 0.4, "num_iterations times", size=8.5, ha="left")
    flow(ax, left, top, width, [
        ("10 chunks of 200 frames that\nrandom.sample selects", "cpu"),
        ("for each chunk: the shifts of its\nframes onto the template (Section 3.3)", "kernel"),
        ("for each chunk: its frames corrected\n(Section 3.5), chunk_mean: their mean", "kernel"),
        ("means: the mean of each chunk", "buffer"),
        ("pixel_median: the median of each\npixel over the 10 means", "kernel"),
    ], height=1.9, gap=0.9)
    # the new template replaces the template, outside the box of the iteration
    x = left - 1.8
    y = bottom - 0.95
    ax.plot([left, x, x], [y, y, 5.95], color=BLACK, lw=1.0)
    arrow(ax, (x, 5.95), (left, 5.95))
    arrow(ax, (left + width / 2, 6.7), (left + width / 2, top))
    # the chunks of a movie of 11,796 frames, by their first frames
    cx, cy, cw, ch = 25.0, 10.0, 2.0, 1.3
    labels = ["0", "200", "400", "600", "...", "11,400", "11,596"]
    selected = {1, 3, 5}
    for i, label in enumerate(labels):
        box(ax, cx + i * cw, cy, cw, ch, label, fill=GRAY if i in selected else "white", size=7.5)
    for i, line in enumerate(["The 59 chunks of a movie of 11,796", "frames, by their first frames. The",
                              "last chunk ends at the last frame.", "Some of the 10 selected chunks are gray."]):
        text(ax, cx, cy + ch + 0.9 + 0.75 * i, line, size=8.5, ha="left")
    flow_legend(ax, 1.0, 24.6, {"kernel": "a kernel or a method that runs kernels", "buffer": "a buffer",
                                "cpu": "data on the CPU"})
    save(fig, "template_iterations")


@figure
def valid_shifts():
    """the positions of the cross-correlation of a frame of 512 by 512 pixels that max_shifts (15, 15) allows"""
    fig, ax = new_figure(36, 15.6)
    left, top, size, band = 9.0, 2.4, 11.0, 1.6
    box(ax, left, top, size, size, lw=1.2)
    for x in (left, left + size - band):
        for y in (top, top + size - band):
            box(ax, x, y, band, band, fill=GRAY, lw=1.0)
    for v in (left + band, left + size - band):
        ax.plot([v, v], [top, top + size], color=BLACK, lw=0.6, linestyle="--")
    for h in (top + band, top + size - band):
        ax.plot([left, left + size], [h, h], color=BLACK, lw=0.6, linestyle="--")
    text(ax, left + size / 2, top + size / 2, "invalid: −|amax|", size=9)
    text(ax, left + band / 2, top - 0.5, "0 … 15", size=7.5)
    text(ax, left + size - band / 2, top - 0.5, "496 … 511", size=7.5)
    text(ax, left + size / 2, top - 1.5, "columns of the cross-correlation", size=8.5)
    text(ax, left - 0.3, top + band / 2, "0 … 15", size=7.5, ha="right")
    text(ax, left - 0.3, top + size - band / 2, "496 … 511", size=7.5, ha="right")
    text(ax, left - 3.6, top + size / 2, "rows", size=8.5, rotation=90)
    x_text = left + size + 2.0
    callout(ax, "valid: rows 0 to 15 and columns 0 to 15", (left + size - band / 2 - 0.3, top + band / 2),
            (x_text, top + 0.4), size=8.5, ha="left")
    callout(ax, "valid: rows 496 to 511 and columns 496 to 511",
            (left + size - band / 2 - 0.3, top + size - band / 2), (x_text, top + size - 0.4), size=8.5, ha="left")
    for i, line in enumerate(["Position (row, column) is a shift of the template onto",
                              "the frame: row r is a shift of r rows, or of r − 512",
                              "rows from row 256 on, and a column likewise. A valid",
                              "row is at most 15 or at least 496, a valid column",
                              "likewise. The gray positions have a valid row and a",
                              "valid column."]):
        text(ax, x_text, top + 3.0 + 0.75 * i, line, size=8.5, ha="left")
    save(fig, "valid_shifts")


@figure
def subpixel_grids():
    """the grids of the three subpixel rounds around the current shift"""
    fig, ax = new_figure(40, 16.0)
    panels = [(1.5, 13, "round 1: offsets −0.6 to 0.6,\nstep 0.1", (9, 4)),
              (14.5, 12, "round 2: offsets −0.06 to\n0.05, step 0.01", (4, 8)),
              (27.5, 12, "round 3: offsets −0.006 to\n0.005, step 0.001", (7, 5))]
    for left, n, title, best in panels:
        top, step = 2.6, 0.75
        text(ax, left + 5.0, 1.0, title, size=8.5)
        center = 6
        for a in range(n):
            for b in range(n):
                x, y = left + 0.5 + b * step, top + a * step
                if (a, b) == best:
                    ax.add_patch(Circle((x, y), 0.2, facecolor=BLACK, edgecolor=BLACK))
                elif (a, b) == (center, center):
                    ax.add_patch(Circle((x, y), 0.22, facecolor="white", edgecolor=BLACK, lw=1.2))
                else:
                    ax.add_patch(Circle((x, y), 0.08, facecolor=DARK, edgecolor="none"))
    for x0, x1 in ((11.0, 14.3), (24.0, 27.3)):
        arrow(ax, (x0, 6.0), (x1, 6.0))
    ax.add_patch(Circle((2.0, 13.4), 0.22, facecolor="white", edgecolor=BLACK, lw=1.2))
    text(ax, 2.6, 13.4, "the center: the current shift", size=8.5, ha="left")
    ax.add_patch(Circle((15.0, 13.4), 0.2, facecolor=BLACK, edgecolor=BLACK))
    text(ax, 15.6, 13.4, "the maximum: the center of the next round", size=8.5, ha="left")
    text(ax, 2.0, 14.6, "Each point is a row offset and a column offset of the grid, added to the current shift.",
         size=8.5, ha="left")
    save(fig, "subpixel_grids")


@figure
def fft_line_halves():
    """the two lines of workgroup memory of a kernel, and the halves that the stages of an FFT alternate"""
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
def real_rows_spectra():
    """two real rows of 8 values as the real and imaginary parts of one complex row, and the half spectra of the two"""
    fig, ax = new_figure(40, 15.6)
    left, w, h = 10.0, 1.9, 1.0

    def row(x, y, labels, fill="white", label="", size=8):
        for i, value in enumerate(labels):
            box(ax, x + i * w, y, w, h, value, fill=fill, lw=0.8, size=size)
        if label:
            text(ax, x - 0.4, y + h / 2, label, size=8.5, ha="right")

    row(left, 0.8, [f"a{i}".translate(SUBSCRIPTS) for i in range(8)], label="row y")
    row(left, 2.0, [f"b{i}".translate(SUBSCRIPTS) for i in range(8)], label="row y + 1")
    arrow(ax, (left + 4 * w, 3.2), (left + 4 * w, 4.4))
    row(left, 4.4, [f"a{i} + i b{i}".translate(SUBSCRIPTS) for i in range(8)], fill=LIGHT,
        label="line: one complex row", size=7.5)
    arrow(ax, (left + 4 * w, 5.6), (left + 4 * w, 6.8))
    text(ax, left + 4 * w + 0.4, 6.2, "the FFT of the 8 values", size=8, ha="left")
    row(left, 6.8, [f"U{i}".translate(SUBSCRIPTS) for i in range(8)], fill=LIGHT, label="U")
    # the two half spectra side by side, both from U
    a_x, b_x, y = left - 4.0, left + 10.0, 10.6
    arrow(ax, (left + 2.0 * w, 8.0), (a_x + 2.5 * w, y))
    arrow(ax, (left + 6.0 * w, 8.0), (b_x + 2.5 * w, y))
    text(ax, a_x + 2.5 * w - 1.0, 9.2, "(U[k] + conj(U[(8 − k) mod 8])) / 2", size=8, ha="right")
    text(ax, b_x + 2.5 * w + 1.0, 9.2, "(U[k] − conj(U[(8 − k) mod 8])) / 2i", size=8, ha="left")
    row(a_x, y, [f"A{i}".translate(SUBSCRIPTS) for i in range(5)], fill=GRAY)
    row(b_x, y, [f"B{i}".translate(SUBSCRIPTS) for i in range(5)], fill=GRAY)
    text(ax, a_x + 2.5 * w, y + 1.6, "the FFT of row y, k = 0 to 4", size=8.5)
    text(ax, b_x + 2.5 * w, y + 1.6, "the FFT of row y + 1, k = 0 to 4", size=8.5)
    text(ax, left + 4 * w, y + 3.0, "Values 5 to 7 of each FFT are the conjugates of values 3 to 1, so the spectrum "
         "keeps n_half = 8 / 2 + 1 = 5 values of each row.", size=8.5)
    save(fig, "real_rows_spectra")


@figure
def correlation_peaks():
    """the two rows of the cross-correlation of a workgroup of cross_correlation_peaks, and the peaks of a frame"""
    fig, ax = new_figure(40, 13.2)
    left, top, w, h, n = 5.0, 1.8, 1.1, 0.8, 10
    text(ax, left + n * w / 2, top - 0.9, "the cross-correlation of frame t", size=9)
    for r in range(8):
        for c in range(n):
            box(ax, left + c * w, top + r * h, w, h, fill=GRAY if r in (2, 3) else "white", lw=0.5)
    text(ax, left - 0.3, top + 2.5 * h, "row y", size=7.5, ha="right")
    text(ax, left - 0.3, top + 3.5 * h, "row y + 1", size=7.5, ha="right")
    text(ax, left + n * w / 2, top + 8 * h + 0.6, "...", size=9)
    # the peaks of frame t
    px, py, pw = 21.0, 3.0, 2.3
    text(ax, px + 3 * pw, py - 0.8, "peaks of frame t: one vec4 for each row", size=8.5)
    labels = ["row 0", "row 1", "row y", "row y + 1", "…", "last row"]
    for i, label in enumerate(labels):
        box(ax, px + i * pw, py, pw, 1.0, label, fill=GRAY if i in (2, 3) else "white", lw=0.8, size=7.5)
    arrow(ax, (left + n * w, top + 3 * h), (px + 3 * pw, py + 1.0))
    text(ax, (left + n * w + px) / 2, top + 3 * h - 0.9, "workgroup (y / 2, t)", size=8.5)
    for i, line in enumerate(["x: the maximum of the row", "y: the maximum of its valid columns",
                              "z: the first valid column with that maximum", "w: 0"]):
        text(ax, px + 1.0, py + 1.8 + 0.7 * i, line, size=8, ha="left")
    node(ax, px, py + 5.4, 6 * pw, 1.5, "integer_shifts: one workgroup for all frames of the batch", "kernel")
    arrow(ax, (px + 3 * pw, py + 4.6), (px + 3 * pw, py + 5.4))
    node(ax, px, py + 7.9, 6 * pw, 1.3, "batch_shifts: the integer shift of each frame", "buffer")
    arrow(ax, (px + 3 * pw, py + 6.9), (px + 3 * pw, py + 7.9))
    save(fig, "correlation_peaks")


@figure
def patch_layout():
    """the patches along a side of 512 pixels with masknmf's defaults, and masknmf's own last patch"""
    fig, ax = new_figure(40, 9.6)
    left, scale = 3.0, 34.0 / 512
    text(ax, left + 256 * scale, 0.7, "the 11 patches of a side of 512 pixels: 54 pixels each", size=8.5)
    starts = [0, 46, 92, 138, 184, 230, 276, 322, 368, 414, 458]
    for i, start in enumerate(starts):
        shown = i in (0, 1, 2, 9, 10)
        box(ax, left + start * scale, 1.6 + (i % 2) * 1.3, 54 * scale, 1.0, f"patch {i}" if shown else "",
            fill=GRAY if shown else LIGHT, lw=0.8, size=7)
    axis_y = 4.6
    ax.plot([left, left + 512 * scale], [axis_y, axis_y], color=BLACK, lw=1.0)
    for value in (0, 46, 92, 414, 458, 512):
        x = left + value * scale
        ax.plot([x, x], [axis_y - 0.15, axis_y + 0.15], color=BLACK, lw=1.0)
        text(ax, x, axis_y + 0.6, str(value), size=7.5)
    # masknmf's last patch
    y = 6.6
    box(ax, left + 460 * scale, y, 52 * scale, 1.0, "52 pixels", fill="white", lw=0.8, size=7)
    callout(ax, "masknmf's last patch starts at 460", (left + 460 * scale, y + 0.5), (left + 330 * scale, y + 0.5),
            size=8.5, ha="right")
    save(fig, "patch_layout")


@figure
def band_window():
    """masknmf's window of a band of 96 rows of a frame of 512 by 512 pixels, with a guard band of 16 rows"""
    fig, ax = new_figure(40, 13.4)
    left, top, frame_w, frame_h = 9.0, 1.6, 10.5, 10.5
    scale = frame_h / 512
    box(ax, left, top, frame_w, frame_h, lw=1.2)
    text(ax, left + frame_w / 2, top + 0.6, "the frame, 512 by 512 pixels", size=8.5)
    band_top, band_h = top + 96 * scale, 96 * scale
    win_top, win_h = top + 80 * scale, 128 * scale
    pad = 24 * scale
    box(ax, left - pad, win_top, frame_w + 2 * pad, win_h, fill=LIGHT, lw=0.0)
    box(ax, left, band_top, frame_w, band_h, "the band: rows 96 to 191", fill=GRAY, lw=1.0, size=8.5)
    ax.add_patch(Rectangle((left - pad, win_top), frame_w + 2 * pad, win_h, facecolor="none", edgecolor=BLACK,
                           lw=1.2, linestyle="--"))
    vertical_bracket(ax, win_top, band_top, left - pad - 0.6, "16 guard rows", size=8)
    vertical_bracket(ax, band_top + band_h, win_top + win_h, left - pad - 0.6, "16 guard rows", size=8)
    x_text = left + frame_w + pad + 1.6
    callout(ax, "the window: 128 rows from row 80, next_fast_len(96 + 2 × 16)", (left + frame_w + pad, win_top + 0.3),
            (x_text, win_top - 1.4), size=8.5, ha="left")
    callout(ax, "24 columns on each side: copies of the\nedge columns, 560 = next_fast_len(512 + 2 × 15)",
            (left + frame_w + pad / 2, win_top + win_h / 2), (x_text, win_top + win_h / 2 + 1.0), size=8.5,
            ha="left")
    for i, line in enumerate(["The guard band of an axis is the ceil of the largest", "shift of the movie plus 12 "
                              "pixels, here 16 rows", "for a largest row shift of 3.2 pixels, and 15 columns",
                              "for a largest column shift of 2.1 pixels."]):
        text(ax, x_text, win_top + win_h + 1.6 + 0.75 * i, line, size=8.5, ha="left")
    save(fig, "band_window")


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
        ("window_rows: the rows of the band of\ncolumns 2x and 2x + 1 of frame t", "buffer"),
    ])
    text(ax, 25.4, 0.6, "shift_rows, 256 invocations", size=9)
    flow(ax, 18.4, 1.4, 14.0, [
        ("window_rows: rows 2y and 2y + 1 of frame t", "buffer"),
        ("rows 2y and 2y + 1 of the window, in lines 0 and 1", "kernel"),
        ("the FFTs of the two lines, 128 invocations per line", "kernel"),
        ("times the ramp of s2: the Hermitian part of row 2y\nplus i times that of row 2y + 1, in line 0", "kernel"),
        ("the inverse FFT of line 0, by the 256 invocations", "kernel"),
        ("rows: row 2y from the real parts and row 2y + 1\nfrom the imaginary parts, in int16", "buffer"),
    ])
    flow_legend(ax, 1.4, 16.8, {"kernel": "a step of the workgroup, in workgroup memory", "buffer": "a buffer"})
    save(fig, "shift_steps")


@figure
def batch_parts():
    """the two passes over the parts of a batch of motion_correct"""
    fig, ax = new_figure(40, 21.0)
    left, width = 1.5, 17.0
    text(ax, left + width / 2, 0.7, "for each part of the batch", size=9)
    bottom = flow(ax, left, 1.6, width, [
        ("the raw frames of the part", "cpu"),
        ("raw: the raw frames, uploaded", "buffer"),
        ("real_fft_rows and fft_columns", "kernel"),
        ("spectrum: the half spectra times the\nconjugate half spectrum of the template", "buffer"),
        ("ifft_columns and cross_correlation_peaks,\nfor 32 frames at a time", "kernel"),
        ("peaks: the maxima of each row", "buffer"),
    ], height=1.7, gap=0.9)
    right = 21.5
    node(ax, right, 1.6, width, 1.7, "integer_shifts: after the last part", "kernel")
    # from the peaks to integer_shifts, through the space between the columns
    gap_x = (left + width + right) / 2
    ax.plot([left + width, gap_x, gap_x], [bottom - 0.85, bottom - 0.85, 2.45], color=BLACK, lw=1.0)
    arrow(ax, (gap_x, 2.45), (right, 2.45))
    text(ax, right + width / 2 + 0.5, 4.3, "for each part of the batch", size=9, ha="left")
    flow(ax, right, 5.3, width, [
        ("with more than one part: the raw frames read,\nuploaded and transformed again", "kernel"),
        ("subpixel_sums and subpixel_step,\nthree rounds", "kernel"),
        ("the shifts of the frames of the part", "buffer"),
    ], height=1.7, gap=0.9)
    arrow(ax, (right + width / 2, 3.3), (right + width / 2, 5.3))
    flow_legend(ax, 1.0, 20.2, {"kernel": "a kernel or a method that runs kernels", "buffer": "a buffer",
                                "cpu": "data on the CPU"})
    save(fig, "batch_parts")


@figure
def motion_correction_reads():
    """the motion correction reads of the row groups of the compression"""
    fig, ax = new_figure(40, 17.0)
    left, top, frame_w, group_h = 8.0, 1.6, 12.0, 2.2
    for g in range(6):
        box(ax, left, top + g * group_h, frame_w, group_h, f"row group {g}", fill=GRAY if g < 3 else LIGHT, lw=1.0,
            size=8.5)
    text(ax, left + frame_w / 2, top - 1.0, "the rows of a frame", size=8.5)
    vertical_bracket(ax, top, top + 3 * group_h, left - 0.6, "read 0")
    vertical_bracket(ax, top + 3 * group_h, top + 6 * group_h, left - 0.6, "read 1")
    x_text = left + frame_w + 2.0
    for i, line in enumerate(["A read holds as many consecutive row groups as fit in",
                              "the GPU memory, with the buffers of a stage of the",
                              "compression and of the motion correction. It reads",
                              "the rows of its row groups of all frames from the raw",
                              "movie, with the guard rows of a rigid window or the",
                              "rows that a piecewise rigid band samples, and writes",
                              "the corrected rows into the tiles of its row groups.",
                              "Then the compression decomposes its row groups,",
                              "and the next read follows."]):
        text(ax, x_text, top + 0.6 + 0.75 * i, line, size=8.5, ha="left")
    ax.add_patch(Rectangle((left - 0.25, top - 0.4), frame_w + 0.5, 3 * group_h + 0.8, facecolor="none",
                           edgecolor=BLACK, lw=1.0, linestyle="--"))
    callout(ax, "the band of read 0 with its guard rows", (left + frame_w + 0.25, top + 3 * group_h + 0.4),
            (x_text, top + 3 * group_h + 3.6), size=8.5, ha="left")
    save(fig, "motion_correction_reads")


@figure
def estimation_in_read():
    """the batches of MotionCorrectionWithEstimation and the windows that correct them"""
    fig, ax = new_figure(40, 12.0)
    left, top, w, h = 8.0, 2.2, 4.2, 1.4
    lengths = ["560", "560", "567", "567", "567", "567", "567"]
    for i, length in enumerate(lengths):
        label = f"batch {i}" if i < 6 else "…"
        box(ax, left + i * w, top, w, h, label, fill=GRAY if i < 2 else "white", lw=1.0, size=8.5)
        text(ax, left + i * w + w / 2, top + h + 0.6, length, size=8.5)
    text(ax, left - 0.4, top + h + 0.6, "window rows", size=8.5, ha="right")
    text(ax, left + 3.5 * w, top - 0.8, "the frames of a movie of 512 rows, in batches of 300 frames", size=8.5)
    callout(ax, "a row shift of 12.5 pixels: a guard band\nof 25 rows, and a window of 567 rows",
            (left + 2.5 * w, top + h + 1.0), (left + 5.0 * w, top + h + 3.0), size=8.5)
    for i, line in enumerate([
        "For each batch, motion_correct estimates the shifts, and MotionCorrection corrects the frames "
        "from the buffer",
        "of the estimation, with the window of the largest shifts so far. After the last batch, it reads "
        "and corrects the",
        "frames of the gray batches again, with the window of the final largest shifts.",
    ]):
        text(ax, left - 5.0, top + h + 5.0 + 0.75 * i, line, size=8.5, ha="left")
    save(fig, "estimation_in_read")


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
    """
    the 1,024 pixels of a block of 32-by-32 pixels, the 2 workgroups of block_sketch that compute them, and the two
    pixels of invocation 0
    """
    fig, ax = new_figure(25, 11.6)
    left, top, s = 2.0, 1.0, 0.3
    for band in range(2):
        y = top + band * 16 * s
        fill = GRAY if band == 1 else "white"
        ax.add_patch(Rectangle((left, y), 32 * s, 16 * s, facecolor=fill, edgecolor=BLACK, lw=1.4))
        for i in range(1, 32):
            ax.plot([left + i * s] * 2, [y, y + 16 * s], color=BLACK, lw=0.2)
        for i in range(1, 16):
            ax.plot([left, left + 32 * s], [y + i * s] * 2, color=BLACK, lw=0.2)
        text(ax, left + 32 * s + 0.6, y + 8 * s, f"workgroup {band} of the block: rows {16 * band} to "
                                                 f"{16 * band + 15},\npixels {512 * band} to {512 * band + 511}",
             size=8, ha="left")
    # pixels 0 and 256 of workgroup 0: column 0 of rows 0 and 8
    for row in (0, 8):
        ax.add_patch(Rectangle((left, top + row * s), s, s, facecolor=DARK, edgecolor=BLACK, lw=0.6))
    text(ax, left, top + 32 * s + 0.6, "the pixels of a block, two per invocation: invocation i of a workgroup "
                                       "computes its pixels i and i + 256", size=8.5, ha="left")
    save(fig, "block_sketch_workgroups")


@figure
def block_projection_reads():
    """the tiles of a block in their frames, what a workgroup of block_projection reads, and what invocation 1 reads"""
    fig, ax = new_figure(33, 10.6)
    left, top, w, h = 8.0, 1.8, 3.0, 0.85
    frames = ["frame 0", "frame 1", "...", "frame 256", "frame 257", "...", "frame 511", "frames 512\nto T − 1"]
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
            fill = DARK if frame in ("frame 1", "frame 257") else (GRAY if c < 7 else "white")
            box(ax, left + c * w, y, w, h, fill=fill, lw=0.7)
    legend(ax, 2.0, top + 5 * h + 1.0, GRAY, "read by workgroup (b, 0): frames 0 to 511 of block b")
    legend(ax, 2.0, top + 5 * h + 2.0, DARK, "read by invocation 1: frames 1 and 257")
    text(ax, 2.0, top + 5 * h + 3.0,
         "Each box is the 16 pixels of a tile in one frame. The lines are far apart in memory.", size=8, ha="left")
    save(fig, "block_projection_reads")


@figure
def compression_stages():
    """the kernels of the GPU stage of a batch of blocks and the work on the CPU after it"""
    fig, ax = new_figure(28, 23.3)
    flow(ax, 2.0, 0.6, 22.0, [
        ("normal writes Ω, block_sketch computes S₁ = XΩ,\nblock_qr the Q of its QR decomposition", "kernel"),
        ("4 power iterations: block_projection computes (XᵀQ)ᵀ, the TSQR\n"
         "kernels Z, block_sketch XZ, block_qr the Q of XZ", "kernel"),
        ("block_projection computes P₁ = QᵀX,\n"
         "cell_gram its Gram matrix P₁P₁ᵀ, row_sums the sums of its rows", "kernel"),
        ("block_pca: the SVD of P₁ from its Gram matrix,\nthe PCA of the projection", "kernel"),
        ("rows_combination computes D, block_sketch S₂ = XDᵀ", "kernel"),
        ("block_svd: the SVD of S₂ gives the spatial components O", "kernel"),
        ("rows_combination computes the temporal components,\nrow_roughness the sums of their roughness", "kernel"),
        ("the roughness statistics and the selection", "cpu"),
    ], height=1.8, gap=0.9)
    flow_legend(ax, 2.0, 22.5, {"kernel": "kernels of the GPU stage", "cpu": "work on the CPU after the readback"})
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
def local_correlation_bands_sets():
    """
    local_correlation_bands in the set notation of docs/optimizations_demixing.md: the bands H_0, H_1, H_2 and H_31,
    each the 32 cells C_{16h,0} to C_{16h,496} of the frame rows 16h to 16h + 15, and frame row 15, the last frame row
    of H_0, that H_1 needs
    """
    fig, ax = new_figure(31.6, 13.4)
    left, top, s = 8.0, 0.9, 2.1
    bands = [0, 1, 2, None, 31]
    first_columns = [0, 16, 32, None, 496]
    for b, h in enumerate(bands):
        y = top + b * s
        if h is None:
            text(ax, left - 2.0, y + s / 2, "⋮", size=9)
            for c, n0 in enumerate(first_columns):
                if n0 is not None:
                    text(ax, left + (c + 0.5) * s, y + s / 2, "⋮", size=9)
            continue
        text(ax, left - 0.3, y + s / 2, rf"$\mathcal{{H}}_{{{h}}}$: frame rows {16 * h} to {16 * h + 15}", size=8.5,
             ha="right")
        for c, n0 in enumerate(first_columns):
            if n0 is None:
                text(ax, left + (c + 0.5) * s, y + s / 2, "⋯", size=9)
                continue
            box(ax, left + c * s, y, s, s, fill=GRAY if h == 1 else "white", lw=0.8)
            text(ax, left + (c + 0.5) * s, y + s / 2, rf"$\mathcal{{C}}_{{{16 * h},{n0}}}$", size=8)
    # frame row 15, the last frame row of H_0
    for c, n0 in enumerate(first_columns):
        if n0 is not None:
            ax.add_patch(Rectangle((left + c * s, top + s - s / 16), s, s / 16, facecolor=BLACK, edgecolor="none"))
    right = left + 5 * s
    callout(ax, r"frame row 15, the last frame row of $\mathcal{H}_0$", (right, top + s - s / 32),
            (right + 5.6, top + 0.2), size=8.5)
    callout(ax, r"a cell: $16 \times 16$ pixels", (right, top + 2.5 * s), (right + 5.6, top + 2.5 * s), size=8.5)
    text(ax, left - 4.6, top + 5 * s + 0.8, r"For the gray band $\mathcal{H}_1$, GPU memory holds its residual traces "
                                           r"and those of the black frame row above it.", size=8.5, ha="left")
    save_svg_and_png(fig, "local_correlation_bands_sets")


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
def trace_statistics_slots_sets():
    """
    trace_statistics_slots for a trace of 11,796 frames, in the words of docs/optimizations_demixing.md: its 2,949 vec4s
    in 512 invocations, every 512th vec4 in the 6 slots of an invocation, slot 5 only in the invocations 0 to 388
    """
    n4, wg_size = 2949, 512
    fig, ax = new_figure(32.4, 10.8)
    left, top, h = 4.2, 1.2, 1.2
    # the columns of the invocations, and narrow columns of dots between them
    columns = [0, 1, 2, None, 388, 389, None, 511]
    widths = [1.8 if lid is None else 4.0 for lid in columns]
    x = left
    for lid, w in zip(columns, widths):
        text(ax, x + w / 2, top - 0.5, "..." if lid is None else f"invocation {lid}", size=8)
        for slot in range(6):
            y = top + slot * h
            v = None if lid is None else lid + wg_size * slot
            if v is None:
                text(ax, x + w / 2, y + h / 2, "...", size=8)
            elif v >= n4:
                box(ax, x, y, w, h, "no frames", fill=LIGHT, size=8)
            else:
                mine = lid == 0
                box(ax, x, y, w, h, f"frames\n{4 * v:,} to {4 * v + 3:,}", fill=DARK if mine else "white", size=8,
                    color="white" if mine else BLACK)
        x += w
    for slot in range(6):
        text(ax, left - 0.3, top + (slot + 0.5) * h, f"slot {slot}", size=8, ha="right")
    for i, line in enumerate(["A trace of 11,796 frames is 2,949 vec4s. Each box is a vec4 of 4 frames, and each "
                              "invocation holds every 512th vec4",
                              "of the trace in its slots. Slot 5 holds a vec4 of the trace only in the invocations 0 "
                              "to 388. Invocation 0 holds the dark vec4s."]):
        text(ax, 1.0, top + 6 * h + 0.9 + 0.75 * i, line, size=8.5, ha="left")
    save(fig, "trace_statistics_slots_sets")


@figure
def neighbor_pairs(set_notation: bool = False):
    """
    the 8 neighbors of pixel x and the pixel that stores the sum of each of them with x; with set_notation, in the
    notation of docs/optimizations_demixing.md: the adjacent pixels A_x, numbered with the 512 pixels of a frame row,
    and the pixel that holds each sum
    """
    fig, ax = new_figure(24.6, 10.6)
    left, top, s = 2.0, 1.4, 2.6
    if set_notation:
        cells = {
            (0, 0): ("$x - 513$", "at $x$:\nabove left"), (0, 1): ("$x - 512$", "at $x$:\nabove"),
            (0, 2): ("$x - 511$", "at $x$:\nabove right"),
            (1, 0): ("$x - 1$", "at $x$:\nleft"), (1, 2): ("$x + 1$", "at $x + 1$:\nleft"),
            (2, 0): ("$x + 511$", "at $x + 511$:\nabove right"), (2, 1): ("$x + 512$", "at $x + 512$:\nabove"),
            (2, 2): ("$x + 513$", "at $x + 513$:\nabove left"),
        }
        center, pixel_style, stored_size = "$x$", {"size": 9.5}, 8
        notes = [r"Each box is a pixel. The 8 boxes around $x$ are the",
                 r"pixels of $\mathcal{A}_x$. A frame row has 512 pixels, so",
                 r"$x - 512$ is the pixel above $x$.", "",
                 "A box gives the pixel that holds the sum of the box's pixel",
                 "with $x$, and which of the four sums of that pixel it is.", "",
                 "neighbor_correlations computes the four sums of $x$ with",
                 "the gray pixels, and $x$ holds them. The pixels to its right,",
                 "below it, below left and below right hold the other four",
                 "sums of $x$."]
    else:
        cells = {
            (0, 0): ("x − w − 1", "at x:\nup left"), (0, 1): ("x − w", "at x:\nup"),
            (0, 2): ("x − w + 1", "at x:\nup right"),
            (1, 0): ("x − 1", "at x:\nleft"), (1, 2): ("x + 1", "at x + 1:\nleft"),
            (2, 0): ("x + w − 1", "at x + w − 1:\nup right"), (2, 1): ("x + w", "at x + w:\nup"),
            (2, 2): ("x + w + 1", "at x + w + 1:\nup left"),
        }
        center, pixel_style, stored_size = "x", {"size": 7.5, "weight": "bold"}, 7
        notes = ["Each box is a pixel, and w is the number of pixels in a row.",
                 "A box gives the pixel that stores the sum of the box's pixel",
                 "with x, and which of the four sums of that pixel it is.", "",
                 "neighbor_correlations computes the four sums of x with",
                 "the gray pixels. Each of the other four sums of x is a",
                 "sum of a neighbor of x, stored at that neighbor."]
    for r in range(3):
        for c in range(3):
            x, y = left + c * s, top + r * s
            if (r, c) == (1, 1):
                box(ax, x, y, s, s, center, fill=DARK, size=11, color="white")
                continue
            pixel, stored = cells[(r, c)]
            box(ax, x, y, s, s, fill=GRAY if r == 0 or (r, c) == (1, 0) else "white", lw=1.0)
            text(ax, x + s / 2, y + 0.55, pixel, **pixel_style)
            text(ax, x + s / 2, y + 1.6, stored, size=stored_size)
    right = left + 3 * s + 1.2
    for i, line in enumerate(notes):
        text(ax, right, top + 0.6 + 0.75 * i, line, size=8.5, ha="left")
    if set_notation:
        save_svg_and_png(fig, "neighbor_pairs_sets")
    else:
        save(fig, "neighbor_pairs")


@figure
def neighbor_pairs_sets():
    """neighbor_pairs in the notation of docs/optimizations_demixing.md"""
    neighbor_pairs(set_notation=True)


@figure
def neighbor_correlations_region(set_notation: bool = False):
    """
    the region of 17-by-18 pixels in workgroup memory of a workgroup of neighbor_correlations; with set_notation, in the
    notation of docs/optimizations_demixing.md: the pixel in frame row m_0 + mu and frame column n_0 + nu, for the cell
    C_{m_0 n_0} and its border
    """
    if set_notation:
        fig, ax = new_figure(27.0, 16.4)
        left, top, s = 4.6, 2.2, 0.7
    else:
        fig, ax = new_figure(27.0, 15.0)
        left, top, s = 6.4, 2.0, 0.62
    for c in range(18):
        if set_notation:
            text(ax, left + (c + 0.5) * s, top - 0.4, f"{c - 1}".replace("-", "−"), size=7.5)
        else:
            text(ax, left + (c + 0.5) * s, top - 0.4, str(c - 1), size=6)
    for r in range(17):
        if set_notation:
            text(ax, left - 0.3, top + (r + 0.5) * s, f"{r - 1}".replace("-", "−"), size=7.5, ha="right")
        else:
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
    right = left + 18 * s + 1.0
    if set_notation:
        text(ax, left + 9 * s, top - 1.2, r"$\nu$: frame column $n_0 + \nu$", size=8.5)
        text(ax, left - 1.5, top + 8.5 * s, r"$\mu$: frame row $m_0 + \mu$", size=8.5, rotation=90)
        notes = [r"The thick square is the cell $\mathcal{C}_{m_0 n_0}$.",
                 "The light pixels are its border:",
                 r"the frame row above it, $\mu = -1$,",
                 "and the frame columns to its left",
                 r"and right, $\nu = -1$ and $\nu = 16$.", "",
                 "Invocation 0 computes the dark",
                 r"pixel, $\mu = \nu = 0$, and reads the",
                 "gray pixels around it.", "",
                 "The workgroup copies each value",
                 "of the region from memory once.",
                 "Up to 5 invocations read each",
                 "value: the invocation of its pixel,",
                 "and those of the pixels to its right,",
                 "below left, below and below right."]
        legend_label = "the border of the cell"
    else:
        text(ax, left + 9 * s, top - 1.2, "columns of the cell, −1 and 16 outside it", size=8)
        notes = ["The thick square is the cell.", "The light pixels are the row",
                 "above the cell and the columns", "to its left and right.", "",
                 "Invocation 0 computes the", "dark pixel, row 0 and", "column 0, and reads the",
                 "gray pixels around it."]
        legend_label = "outside the cell"
    for i, line in enumerate(notes):
        text(ax, right, top + 0.6 + 0.75 * i, line, size=8.5, ha="left")
    legend(ax, left, top + 17 * s + 1.0, LIGHT, legend_label)
    if set_notation:
        save_svg_and_png(fig, "neighbor_correlations_region_sets")
    else:
        save(fig, "neighbor_correlations_region")


@figure
def neighbor_correlations_region_sets():
    """neighbor_correlations_region in the notation of docs/optimizations_demixing.md"""
    neighbor_correlations_region(set_notation=True)


@figure
def initialization_flow(set_notation: bool = False):
    """
    the kernels of initialize_signals, band by band and then for the whole frame; with set_notation, in the notation of
    docs/optimizations_demixing.md
    """
    fig, ax = new_figure(29.4, 26.0)
    x, w = 2.0, 21.0
    if set_notation:
        steps = [
            ("the signals of the last pass, and their background $\\mathbf{U} q_0 q_1$\nonly with carry_background",
             "buffer"),
            ("subtract_ring: $\\mathbf{V} - q_0 q_1$, only with carry_background", "kernel"),
            ("for the band $\\mathcal{H}_h$: residual_traces, SplineDetrender,\n"
             "trace_statistics, neighbor_correlations", "kernel"),
            ("neighbor_average: the local correlation image $\\rho^{\\mathrm{loc}}$", "kernel"),
            ("local_peaks: the superpixels, the peaks of $\\hat{\\rho}^{\\mathrm{loc}}$", "kernel"),
            ("row_sums, a_spmv, the temporal update,\nrow_sums, a_spmv, the spatial update", "kernel"),
            ("trace_products: the dot products $c_i \\cdot c_j$ of the traces\nof the superpixels of each patch",
             "kernel"),
            ("the successive projection of each patch, in float64", "cpu"),
            ("the signals of the last pass and the pure superpixels", "buffer"),
        ]
    else:
        steps = [
            ("the signals of the last pass, without their ring term\nunless carry_background", "buffer"),
            ("subtract_ring: V − q₀q₁, with a ring term", "kernel"),
            ("for the band: residual_traces, the detrender,\ntrace_statistics, neighbor_correlations", "kernel"),
            ("neighbor_average: the local correlation image", "kernel"),
            ("local_peaks: the superpixels", "kernel"),
            ("row_sums, a_spmv, temporal HALS update,\nrow_sums, a_spmv, spatial HALS update", "kernel"),
            ("trace_products: the products of the traces\nof the superpixels of each patch", "kernel"),
            ("successive_projection for each patch", "cpu"),
            ("the signals of the last pass and the pure superpixels", "buffer"),
        ]
    bottom = flow(ax, x, 0.6, w, steps, height=1.7, gap=1.0)
    # the loop over the bands
    y_band = 0.6 + 2 * 2.7 + 0.85
    ax.plot([x + w, x + w + 2.5, x + w + 2.5], [y_band + 0.4, y_band + 0.4, y_band - 0.4], color=BLACK, lw=1.0)
    arrow(ax, (x + w + 2.5, y_band - 0.4), (x + w, y_band - 0.4))
    text(ax, x + w + 2.8, y_band, "the next\nband", size=8, ha="left")
    flow_legend(ax, 1.0, bottom + 1.4, {"kernel": "kernels",
                                        "buffer": "signals and their background" if set_notation else "signals",
                                        "cpu": "work on the CPU"})
    if set_notation:
        save_svg_and_png(fig, "initialization_flow_sets")
    else:
        save(fig, "initialization_flow")


@figure
def initialization_flow_sets():
    """initialization_flow in the notation of docs/optimizations_demixing.md"""
    initialization_flow(set_notation=True)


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
        ("HALS.temporal_update: the traces (Section 6.4),\nunconstrained in the last iteration", "kernel"),
        ("the deletion of the signals whose trace sums to 0,\nin the last iteration whose trace is 0", "kernel"),
        ("every update_frequency (4) iterations:\n_update_supports (Section 6.5)", "kernel"),
        ("after the last iteration: despeckle and refit, the reassignment\n"
         "of the background (Section 6.2), the outputs of the pass (Section 6.6)", "kernel"),
    ], height=1.6, gap=1.1)
    # the loop from the support update back to the ring model
    y_top = 0.6 + 0.8
    y_supports = 0.6 + 5 * 2.7 + 0.8
    ax.plot([x + w, x + w + 2.5, x + w + 2.5], [y_supports, y_supports, y_top], color=BLACK, lw=1.0)
    arrow(ax, (x + w + 2.5, y_top), (x + w, y_top))
    text(ax, x + w + 2.8, (y_top + y_supports) / 2, "the next\niteration", size=8, ha="left")
    save(fig, "demix_iteration")


@figure
def ring_pixels(sets: bool = False):
    """
    the pixels of the ring of radius 10 around a pixel: distance from it within 0.5 pixels of the radius, with sets in
    the notation of docs/optimizations_demixing.md
    """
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
    if sets:
        lines = [r"Each square is a pixel. The dark pixel is $x$.",
                 r"The gray pixels are its ring $\mathcal{R}(x)$ for",
                 f"ring_radius 10: the {n_ring} pixels $x'$ whose distance", r"from $x$ is 9.5 to 10.5 pixels.", "",
                 r"$(\mathcal{R}H)[x, :]$ is the sum of the rows $H[x', :]$",
                 r"of the gray pixels $x' \in \mathcal{R}(x)$."]
    else:
        lines = ["Each square is a pixel. The dark pixel is x,", "and the gray pixels are its ring for",
                 "ring_radius 10: the pixels whose distance", "from x is between 9.5 and 10.5 pixels,",
                 f"{n_ring} pixels.", "", "(RH)ₓ is the sum of the rows of H of the", "gray pixels."]
    for i, line in enumerate(lines):
        text(ax, right, top + 0.6 + 0.75 * i, line, size=8.5, ha="left")
    if sets:
        save_svg_and_png(fig, "ring_pixels_sets")
    else:
        save(fig, "ring_pixels")


@figure
def ring_pixels_sets():
    """ring_pixels in the notation of docs/optimizations_demixing.md"""
    ring_pixels(sets=True)


@figure
def ring_model_flow(sets: bool = False):
    """
    the kernels of an update of the background and the factorizations on the CPU between them, with sets in the
    notation of docs/optimizations_demixing.md
    """
    fig, ax = new_figure(24.4, 33.2)
    if sets:
        labels = [r"a_downsample, rows_combination and transpose: $M$ and $M^\mathsf{T}$",
                  r"normal and gemm_nt: $M\Omega$",
                  r"the QR decomposition of $M\Omega$: $Q$",
                  r"gemm_nt: $Q^\mathsf{T} M$, gram: its Gram matrix",
                  r"the eigendecomposition of the Gram matrix: $Y$ and $\Lambda$",
                  r"gemm_nt: $N$, $\mathbf{V} N^\mathsf{T}$ and $\mathbf{C} N^\mathsf{T}$",
                  r"cell_spmm: the projected residual $\mathbf{E} N^\mathsf{T}$, gram: its Gram matrix",
                  r"the eigendecomposition of the Gram matrix: $W$",
                  r"cell_spmm_t, col_reduce and gemm_nt: $Z$",
                  r"cell_spmm: $H$",
                  r"ring and ring_weights: $\mathcal{R}H$ and the weights $\gamma_x$",
                  r"cell_spmm_t and col_reduce: $q_0$",
                  r"gemm_nt: $q_1$ and $q_1^\mathsf{T}$"]
    else:
        labels = ["a_downsample, rows_combination and transpose: M and Mᵀ", "normal and gemm_nt: MΩ",
                  "the QR decomposition of MΩ: Q", "gemm_nt: QᵀM, gram: its Gram matrix",
                  "the eigendecomposition of the Gram matrix", "gemm_nt: N, VNᵀ and CNᵀ",
                  "cell_spmm: the projected residual, gram: its Gram matrix",
                  "the eigendecomposition of the Gram matrix: W", "cell_spmm_t, col_reduce and gemm_nt: Z",
                  "cell_spmm: H", "ring and ring_weights: RH and the weights γ", "cell_spmm_t and col_reduce: q₀",
                  "gemm_nt: q₁ and q₁ᵀ"]
    kinds = ["kernel", "kernel", "cpu", "kernel", "cpu", "kernel", "kernel", "cpu", "kernel", "kernel", "kernel",
             "kernel", "kernel"]
    flow(ax, 2.0, 0.6, 20.0, list(zip(labels, kinds)), height=1.4, gap=1.0)
    flow_legend(ax, 1.0, 32.4, {"kernel": "kernels", "cpu": "work on the CPU"})
    if sets:
        save_svg_and_png(fig, "ring_model_flow_sets")
    else:
        save(fig, "ring_model_flow")


@figure
def ring_model_flow_sets():
    """ring_model_flow in the notation of docs/optimizations_demixing.md"""
    ring_model_flow(sets=True)


@figure
def ring_region(sets: bool = False):
    """
    the rectangle of a workgroup of ring, the pixels around it that the rings reach, and the two staged rows, with sets
    in the notation of docs/optimizations_demixing.md
    """
    if sets:
        labels = {"rectangle": "the rectangle of one workgroup:\n16 frame rows and 64 frame columns",
                  "radius columns": "10 frame\ncolumns", "columns": "64 frame columns", "radius rows": "10 frame rows",
                  "rows": "16 frame rows", "memory": "workgroup memory:\ntwo arrays of one frame row",
                  "even row": r"frame row $m$, for an even $m$", "next row": r"frame row $m + 1$",
                  "reached": "the pixels outside the rectangle that its rings reach, 0 outside the frame",
                  "staged": r"frame row $m$: one of the 36 frame rows that the workgroup copies into workgroup "
                            "memory, one at a time"}
    else:
        labels = {"rectangle": "the rectangle of workgroup (x, y, j):\n16 rows and 64 columns of pixels",
                  "radius columns": "radius", "columns": "64 columns", "radius rows": "radius\nrows",
                  "rows": "16 rows", "memory": "rows, in workgroup memory:\ntwo arrays of one row",
                  "even row": "row k, for an even k", "next row": "row k + 1",
                  "reached": "the pixels outside the rectangle that its rings reach, 0 outside the frame",
                  "staged": "the row of these pixels that the workgroup stages, row k"}
    fig, ax = new_figure(33, 13.0)
    left, top = 4.0, 1.6
    halo, rect_w, rect_h = 2.0, 12.8, 4.0
    xs = [left, left + halo, left + halo + rect_w]
    ys = [top, top + halo, top + halo + rect_h]
    widths, heights = [halo, rect_w, halo], [halo, rect_h, halo]
    for r in range(3):
        for c in range(3):
            if (r, c) == (1, 1):
                box(ax, xs[c], ys[r], widths[c], heights[r], labels["rectangle"], size=8.5)
            else:
                box(ax, xs[c], ys[r], widths[c], heights[r], fill=LIGHT, lw=1.0)
    total_w, total_h = 2 * halo + rect_w, 2 * halo + rect_h
    bracket(ax, xs[0] + 0.05, xs[1] - 0.05, top - 0.15, labels["radius columns"], size=7.5)
    bracket(ax, xs[1] + 0.05, xs[2] - 0.05, top - 0.15, labels["columns"], size=7.5)
    bracket(ax, xs[2] + 0.05, xs[2] + halo - 0.05, top - 0.15, labels["radius columns"], size=7.5)
    text(ax, left - 0.3, top + halo / 2, labels["radius rows"], size=7.5, ha="right")
    text(ax, left - 0.3, top + halo + rect_h / 2, labels["rows"], size=7.5, ha="right")
    text(ax, left - 0.3, top + halo + rect_h + halo / 2, labels["radius rows"], size=7.5, ha="right")
    # the staged row, in workgroup memory
    yk = top + 0.8
    ax.add_patch(Rectangle((left, yk), total_w, 0.4, facecolor=DARK, edgecolor=BLACK, lw=0.8))
    mx, mw = left + total_w + 3.2, 7.6
    text(ax, mx, top - 0.4, labels["memory"], size=8.5, ha="left")
    box(ax, mx, top + 0.55, mw, 0.9, labels["even row"], fill=DARK, size=8, color="white")
    box(ax, mx, top + 1.75, mw, 0.9, labels["next row"], size=8)
    arrow(ax, (left + total_w, yk + 0.2), (mx, top + 1.0))
    legend(ax, left, top + total_h + 1.2, LIGHT, labels["reached"])
    legend(ax, left, top + total_h + 2.2, DARK, labels["staged"])
    if sets:
        save_svg_and_png(fig, "ring_region_sets")
    else:
        save(fig, "ring_region")


@figure
def ring_region_sets():
    """ring_region in the notation of docs/optimizations_demixing.md"""
    ring_region(sets=True)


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
def superblocks(sets: bool = False):
    """
    the blocks of U by the cell where they start, and the superblocks of 2-by-2 blocks, with sets in the notation of
    docs/optimizations_demixing.md: the blocks B_{m0 n0} and the superblocks P^(2)_{m0 n0} with m0, n0 < 64
    """
    fig, ax = new_figure(23.0, 11.4)
    left, top, s = 2.0, 1.6, 2.2
    for r in range(4):
        for c in range(4):
            superblock = (r // 2, c // 2)
            fill = LIGHT if (superblock[0] + superblock[1]) % 2 else "white"
            if sets:
                box(ax, left + c * s, top + r * s, s, s, rf"$\mathcal{{B}}_{{{16 * r},{16 * c}}}$", fill=fill, size=9,
                    lw=0.6)
            else:
                box(ax, left + c * s, top + r * s, s, s, f"block at\ncell ({r}, {c})", fill=fill, size=7.5, lw=0.6)
    for r in range(2):
        for c in range(2):
            ax.add_patch(Rectangle((left + 2 * c * s, top + 2 * r * s), 2 * s, 2 * s, facecolor="none",
                                   edgecolor=BLACK, lw=2.4))
            if sets:
                # the name of the superblock at its center, where its four blocks meet, on the fill of the superblock
                text(ax, left + (2 * c + 1) * s, top + (2 * r + 1) * s,
                     rf"$\mathcal{{P}}^{{(2)}}_{{{32 * r},{32 * c}}}$", size=9,
                     bbox={"facecolor": LIGHT if (r + c) % 2 else "white", "edgecolor": "none", "pad": 2.0})
    right = left + 4 * s + 1.0
    if sets:
        lines = [r"Each box is a block $\mathcal{B}_{m_0 n_0}$ of $32 \times 32$ pixels,",
                 r"at its top-left cell $\mathcal{C}_{m_0 n_0}$. The thick squares are",
                 r"the superblocks $\mathcal{P}^{(2)}_{m_0 n_0}$ of $2 \times 2$ blocks:",
                 r"$\mathcal{P}^{(2)}_{0,0} = \{\mathcal{B}_{0,0}, \mathcal{B}_{0,16}, \mathcal{B}_{16,0}, "
                 r"\mathcal{B}_{16,16}\}$,",
                 r"the four blocks that contain $\mathcal{C}_{16,16}$."]
    else:
        lines = ["Each box is a block of 32-by-32 pixels,", "at the cell where it starts. The thick",
                 "squares are the superblocks: superblock", "(0, 0) holds the blocks at the cells",
                 "(0, 0), (0, 1), (1, 0) and (1, 1)."]
    for i, line in enumerate(lines):
        text(ax, right, top + 0.6 + 0.75 * i, line, size=8.5, ha="left")
    if sets:
        save_svg_and_png(fig, "superblocks_sets")
    else:
        save(fig, "superblocks")


@figure
def superblocks_sets():
    """superblocks in the notation of docs/optimizations_demixing.md"""
    superblocks(sets=True)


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
def spatial_hals_lookup_sets():
    """
    the case of docs/optimizations_demixing.md, to scale: the 55 values U[x, L_C] of the pixel x = 91,312 of signal 122
    in the cell C = C_{176,176}, in four runs, one for each block B that contains C, and the six pairs (122, B) of
    signal 122 in diff, with the values Delta_122[L_B] that the runs multiply
    """
    fig, ax = new_figure(34, 13.4)
    # the pairs of signal 122 in diff, in increasing order of the block: (block, |L_B|, o_{122,B}), and the blocks of
    # the tile of C_{176,176} with their tile columns
    pairs = [("160,144", 20, 14566), ("160,160", 20, 14586), ("160,176", 7, 14606), ("176,144", 11, 14613),
             ("176,160", 20, 14624), ("176,176", 8, 14644)]
    runs = [("160,160", 0, 19), ("160,176", 20, 26), ("176,160", 27, 46), ("176,176", 47, 54)]
    unit, h = 0.28, 0.9
    dl, dt = 7.6, 7.2
    text(ax, 1.0, 0.6, r"The pixel $x = 91{,}312$ of $\mathcal{S}_{122}$ in $\mathcal{C} = \mathcal{C}_{176,176}$: "
                       r"$m(x) = 178$, $n(x) = 176$, $\mu = 2$, $\nu = 0$", size=9.5, ha="left")

    # the row 16 mu + nu = 32 of the tile, above the pair (122, B_{160,160}) of diff, one box per value
    tl, tt = dl + 20 * unit, 3.6
    text(ax, tl - 0.3, tt - 1.45, r"block $\mathcal{B}$", size=8, ha="right")
    text(ax, tl - 0.3, tt - 0.55, "tile columns", size=8, ha="right")
    text(ax, tl - 0.3, tt + h / 2, r"row 32 of $\mathbf{U}_\mathcal{C}$: $\mathbf{U}[x, \mathcal{L}_\mathcal{C}]$",
         size=8.5, ha="right")
    for c in range(55):
        ax.add_patch(Rectangle((tl + c * unit, tt), unit, h, facecolor=DARK, edgecolor=BLACK, lw=0.2))
    run_centers = {}
    for block, first, last in runs:
        x0, x1 = tl + first * unit, tl + (last + 1) * unit
        ax.add_patch(Rectangle((x0, tt), x1 - x0, h, facecolor="none", edgecolor=BLACK, lw=1.2))
        text(ax, (x0 + x1) / 2, tt - 1.45, rf"$\mathcal{{B}}_{{{block}}}$", size=8.5)
        text(ax, (x0 + x1) / 2, tt - 0.55, f"{first} to {last}", size=7.5)
        run_centers[block] = (x0 + x1) / 2

    # diff: the 86 values of signal 122, between the pairs of signals 121 and 123
    text(ax, dl - 1.3, dt + h / 2, r"diff, the pairs $(122, \mathcal{B})$", size=8.5, ha="right")
    text(ax, dl - 1.3, dt + h + 0.55, r"position $o_{122,\mathcal{B}}$", size=8, ha="right")
    for y in (dt, dt + h):
        ax.plot([dl - 1.0, dl + 86 * unit + 1.0], [y, y], color=BLACK, lw=0.6)
    text(ax, dl - 0.5, dt + h / 2, "…", size=9)
    text(ax, dl + 86 * unit + 0.5, dt + h / 2, "…", size=9)
    x = dl
    for block, n_values, offset in pairs:
        used = block in run_centers
        for c in range(n_values):
            ax.add_patch(Rectangle((x + c * unit, dt), unit, h, facecolor=GRAY if used else "white", edgecolor=BLACK,
                                   lw=0.2))
        ax.add_patch(Rectangle((x, dt), n_values * unit, h, facecolor="none", edgecolor=BLACK, lw=1.2))
        text(ax, x + n_values * unit / 2, dt + h / 2, rf"$\mathcal{{B}}_{{{block}}}$", size=7.5,
             bbox={"facecolor": GRAY if used else "white", "edgecolor": "none", "pad": 1.0})
        ax.plot([x, x], [dt + h, dt + h + 0.2], color=BLACK, lw=0.8)
        text(ax, x, dt + h + 0.55, f"{offset:,}", size=7.5)
        if used:
            arrow(ax, (run_centers[block], tt + h + 0.05), (x + n_values * unit / 2, dt - 0.05))
        x += n_values * unit

    # the sum has its limits below it, so the line after it starts lower
    text(ax, 1.0, dt + h + 1.75, r"$(\mathbf{U}\Delta_{122})_x = \sum_{\mathcal{B} \supseteq \mathcal{C}} "
                                 r"\mathbf{U}[x, \mathcal{L}_\mathcal{B}]\, \Delta_{122}[\mathcal{L}_\mathcal{B}]$: "
                                 "four runs of 20, 7, 20 and 8 products. Each run multiplies the values of its pair in "
                                 "order.", size=9, ha="left")
    text(ax, 1.0, dt + h + 3.0, r"Pair $(122, \mathcal{B})$ holds $\Delta_{122}[\mathcal{L}_\mathcal{B}]$: position "
                                r"$o_{122,\mathcal{B}} + l - \min \mathcal{L}_\mathcal{B}$ holds $\Delta_{122}[l]$.",
         size=9, ha="left")
    legend(ax, 1.0, dt + h + 4.1, GRAY, r"the 4 pairs $(122, \mathcal{B})$ with $\mathcal{B} \supseteq \mathcal{C}$")
    legend(ax, 16.0, dt + h + 4.1, "white", r"the 2 other pairs of signal 122")
    save_svg_and_png(fig, "spatial_hals_lookup_sets")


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
def temporal_hals_partials_reads(sets: bool = False):
    """
    the rows of V and the partial rows of a work item, what workgroup (1, n) and its invocation 0 read and write; with
    sets, in the set notation of docs/optimizations_demixing.md, with brackets that name the rows
    """
    if sets:
        third, last = "frames\n514 to 1,023", "frames\n1,024 to $T - 1$"
        legends = ["the second workgroup of the work item $w$: frames 512 to 1,023",
                   "its invocation 0: frames 512 and 513 of each row"]
        note = ("The workgroup reads the rows of $\\mathbf{V}$ and writes the partial rows. The rows are far apart in "
                "memory.")
    else:
        third, last = "frames\n514 to 1023", "frames\n1024 to T − 1"
        legends = ["read or written by workgroup (1, n): frames 512 to 1023",
                   "read or written by its invocation 0: frames 512 and 513 of every row"]
        note = "The rows of V are read, the partial rows written. The rows are far apart in memory."
    fig, ax = new_figure(31, 11.6)
    left, top, w, h = 8.0, 1.8, 4.6, 0.8
    cols = ["frames\n0 to 511", "frames\n512 and 513", third, last]
    for c, label in enumerate(cols):
        text(ax, left + (c + 0.5) * w, top - 0.6, label, size=7.5)
    rows = ["V: column 0 of the work item", "V: column 1 of the work item", "...", "partial row 0", "...",
            "partial row 31"]
    for r, label in enumerate(rows):
        y = top + r * h + (0.4 if r >= 3 else 0)
        if not sets:
            text(ax, left - 0.3, y + h / 2, label, size=7.5, ha="right")
        for c in range(4):
            if label == "...":
                text(ax, left + (c + 0.5) * w, y + h / 2, "...", size=7)
                continue
            fill = DARK if c == 1 else (GRAY if c == 2 else "white")
            box(ax, left + c * w, y, w, h, fill=fill, lw=0.6)
    if sets:
        vertical_bracket(ax, top + 0.05, top + 3 * h - 0.05, left - 0.45,
                         "the rows $\\mathbf{V}[l, :]$,\n$l \\in \\mathcal{L}_w$")
        vertical_bracket(ax, top + 3 * h + 0.45, top + 6 * h + 0.35, left - 0.45,
                         "the partial rows $z_{i\\mathcal{P}}$,\n$i \\in \\mathcal{I}_w$, at most 32")
    y = top + 6 * h + 1.2
    legend(ax, 1.0, y, GRAY, legends[0])
    legend(ax, 1.0, y + 1.0, DARK, legends[1])
    text(ax, 1.0, y + 2.0, note, size=8.5, ha="left")
    if sets:
        save_svg_and_png(fig, "temporal_hals_partials_reads_sets")
    else:
        save(fig, "temporal_hals_partials_reads")


@figure
def temporal_hals_partials_reads_sets():
    """temporal_hals_partials_reads in the set notation of docs/optimizations_demixing.md"""
    temporal_hals_partials_reads(sets=True)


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
def bitmask_reads(sets: bool = False):
    """
    w_tile and the tile columns of a cell, and what invocation 65 of standard_image_bitmasks reads; with sets, in the
    set notation of docs/optimizations_demixing.md, for the workgroup of the signals J = {0, ..., 63}
    """
    fig, ax = new_figure(35.4, 11.2 if sets else 10.4)
    top, h = 2.6, 0.85
    if sets:
        rows = ["row $l_0$", "row $l_1$", "row $l_2$", "...", "row $l_{r_\\mathcal{C} - 1}$"]
        tile_rows = ["$\\mathbf{U}[\\mathcal{C}, l_0]$", "$\\mathbf{U}[\\mathcal{C}, l_1]$",
                     "$\\mathbf{U}[\\mathcal{C}, l_2]$", "...", "$\\mathbf{U}[\\mathcal{C}, l_{r_\\mathcal{C} - 1}]$"]
        titles = ["$(\\mathbf{V}\\tilde{\\mathbf{C}}^\\mathsf{T})[\\mathcal{L}_\\mathcal{C}, \\mathcal{J}]$ in "
                  "workgroup memory, $\\mathcal{J} = \\{0, \\ldots, 63\\}$",
                  "the tile columns $\\mathbf{U}[\\mathcal{C}, l]$, $l \\in \\mathcal{L}_\\mathcal{C}$"]
        legends = ["the workgroup copies these values of $\\mathbf{V}\\tilde{\\mathbf{C}}^\\mathsf{T}$ once: 64 "
                   "values, 16 vec4s, for each row $l \\in \\mathcal{L}_\\mathcal{C}$",
                   "invocation 65 reads: the signals 16 to 31 in each row $l$, and vec4 1 of each tile column"]
        group_size, vec4_size, row_size = 8, 8, 8
    else:
        rows = ["column 0 of the cell", "column 1 of the cell", "column 2 of the cell", "...", "the last column"]
        tile_rows = ["tile column 0", "tile column 1", "tile column 2", "...", "the last one"]
        titles = ["w_tile in workgroup memory", "the tile columns of the cell in tiles"]
        legends = ["copied from w by the workgroup: the 64 signals of the workgroup for each column of U of the cell, "
                   "16 vec4s", "read by invocation 65: its 16 signals, and its 4 pixels in each tile column"]
        group_size, vec4_size, row_size = 6.5, 7, 7.5
    left, w = 6.0, 3.0
    groups = ["signals\n0 to 15", "signals\n16 to 31", "signals\n32 to 47", "signals\n48 to 63"]
    text(ax, left + 2 * w, top - 1.6, titles[0], size=8.5)
    for c, label in enumerate(groups):
        text(ax, left + (c + 0.5) * w, top - 0.55, label, size=group_size)
    for r, label in enumerate(rows):
        y = top + r * h
        text(ax, left - 0.3, y + h / 2, label, size=row_size, ha="right")
        if label == "...":
            text(ax, left + 2 * w, y + h / 2, "...", size=9)
            continue
        strip(ax, left, y, [""] * 4, w, h, [GRAY, DARK, GRAY, GRAY])
    tl, tw = 22.4, 2.0
    text(ax, tl + 2.5 * tw, top - 1.6, titles[1], size=8.5)
    vec4s = ["vec4 0", "vec4 1", "...", "vec4 63"]
    for c, label in enumerate(vec4s):
        text(ax, tl + (c + 0.5) * tw, top - 0.5, label, size=vec4_size)
    for r, label in enumerate(tile_rows):
        y = top + r * h
        text(ax, tl - 0.3, y + h / 2, label, size=row_size, ha="right")
        if label == "...":
            text(ax, tl + 2 * tw, y + h / 2, "...", size=9)
            continue
        for c, v in enumerate(vec4s):
            if v == "...":
                text(ax, tl + (c + 0.5) * tw, y + h / 2, "...", size=8)
                continue
            box(ax, tl + c * tw, y, tw, h, fill=DARK if v == "vec4 1" else "white", lw=0.8)
    legend(ax, 1.4, top + 5 * h + 1.0, GRAY, legends[0])
    legend(ax, 1.4, top + 5 * h + 2.0, DARK, legends[1])
    if sets:
        text(ax, 1.4, top + 5 * h + 3.0, "Invocation 65 computes the signals 16 to 31 at the 4 pixels of vec4 1. These "
                                         "pixels are in frame row $m_0$ and the frame columns $n_0 + 4$ to $n_0 + 7$ "
                                         "of $\\mathcal{C} = \\mathcal{C}_{m_0 n_0}$.", size=8.5, ha="left")
        save_svg_and_png(fig, "bitmask_reads_sets")
    else:
        save(fig, "bitmask_reads")


@figure
def bitmask_reads_sets():
    """bitmask_reads in the set notation of docs/optimizations_demixing.md"""
    bitmask_reads(sets=True)


@figure
def bitmask_layout(sets: bool = False):
    """
    the words of bits of a signal, 8 for each cell, and the two rows of a cell in each word; with sets, in the set
    notation of docs/optimizations_demixing.md: the cell C_{0,16} with its words 8 to 15 of the row of the signal, its
    frame rows and its tile rows
    """
    if sets:
        cells = ["$\\mathcal{C}_{0,0}$:\nwords 0 to 7", "$\\mathcal{C}_{0,16}$:\nwords 8 to 15",
                 "$\\mathcal{C}_{0,32}$:\nwords 16 to 23", "...", "$\\mathcal{C}_{496,496}$:\nwords 8,184 to 8,191"]
        title = ("the row of signal $i$ in the buffer $\\mathtt{bits}$: 8 words for each cell, the cells in row-major "
                 "order")
        cell_label = "$\\mathcal{C}_{0,16}$: frame rows 0 to 15, frame columns 16 to 31"
        bits = ["bit 0 of word 8: tile row 0, $x = 16$", "bit 31 of word 8: tile row 31, $x = 543$"]
    else:
        cells = ["cell 0:\nwords 0 to 7", "cell 1:\nwords 0 to 7", "cell 2:\nwords 0 to 7", "...",
                 "the last cell:\nwords 0 to 7"]
        title = "row i of the buffer bits: the words of signal i"
        cell_label = "cell 1: 256 pixels"
        bits = ["bit 0 of word 0: pixel 0", "bit 31 of word 0: pixel 31"]
    fig, ax = new_figure(32, 14.6)
    left, top, w, h = 1.6, 1.6, 5.4, 1.0
    strip(ax, left, top, cells, w, h, ["white", GRAY, "white", None, "white"], size=7.5)
    text(ax, left, top - 0.5, title, size=8.5, ha="left")
    gl, gt, s = 7.6, top + h + 2.4, 0.5
    for r in range(16):
        word = r // 2
        for c in range(16):
            fill = LIGHT if word % 2 else "white"
            if (r, c) == (0, 0) or (r, c) == (1, 15):
                fill = DARK
            box(ax, gl + c * s, gt + r * s, s, s, fill=fill, lw=0.3)
        if r % 2 == 0:
            if sets:
                text(ax, gl - 0.3, gt + (r + 1) * s, f"word {8 + word}: frame rows {r} and {r + 1}", size=7.5,
                     ha="right")
            else:
                text(ax, gl - 0.3, gt + (r + 1) * s, f"word {word}: rows {r} and {r + 1}", size=7, ha="right")
    ax.add_patch(Rectangle((gl, gt), 16 * s, 16 * s, facecolor="none", edgecolor=BLACK, lw=1.4))
    arrow(ax, (left + 1.5 * w, top + h), (gl + 8 * s, gt))
    text(ax, gl + 8 * s, gt + 16 * s + 0.6, cell_label, size=8)
    callout(ax, bits[0], (gl + 0.5 * s, gt + 0.5 * s), (gl + 16 * s + 6.0, gt + 0.4), size=8)
    callout(ax, bits[1], (gl + 15.5 * s, gt + 1.5 * s), (gl + 16 * s + 6.0, gt + 2.0), size=8)
    if sets:
        save_svg_and_png(fig, "bitmask_layout_sets")
    else:
        save(fig, "bitmask_layout")


@figure
def bitmask_layout_sets():
    """bitmask_layout in the set notation of docs/optimizations_demixing.md"""
    bitmask_layout(sets=True)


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
def support_update_flow(sets: bool = False):
    """
    the methods of an update of the supports and their kernels; with sets, with the merge candidates of
    docs/optimizations_demixing.md in place of the candidate pairs, and the deletion test on the CPU apart from the
    kernels after a deletion
    """
    candidates, merges = (("the merge candidates", "the merge candidates that pass the test") if sets else
                          ("the candidate pairs", "the pairs to merge"))
    # with sets, the deletion test on the CPU and the kernels after a deletion in two boxes
    deletion = ([("get_signals_to_keep: the deletion test", "cpu"),
                 ("after a deletion: index_select and update_residual", "kernel")] if sets else
                [("get_signals_to_keep, and after a deletion\nindex_select and update_residual", "cpu")])
    fig, ax = new_figure(28, 28.2 if sets else 25.6)
    bottom = flow(ax, 2.0, 0.6, 24.0, [
        ("set_uv_norms: gemm_nt, cell_gram, cell_quadratic_form", "kernel"),
        ("get_merge_pairs: standardize, gemm_nt, standard_image_bitmasks", "kernel"),
        (f"{candidates}, from the dilated supports", "cpu"),
        (f"get_merge_pairs: bitmask_overlaps, and {merges}", "kernel"),
        ("SignalMerger.merge: rank_1_nmf_fit", "kernel"),
        ("update_residual: standardize, gemm_nt, assemble_columns, x_sub_y,\n"
         "trace_products, residual_pixels, residual_support_values", "kernel"),
        *deletion,
        ("expand_masks: trace_products, residual_image_values, scatter", "kernel"),
        ("Demixer._set_signals: the new signals for HALS and FluctuatingBaseline", "cpu"),
    ], height=1.6, gap=1.0)
    flow_legend(ax, 1.0, bottom + 1.4, {"kernel": "a method that runs kernels", "cpu": "work on the CPU"})
    save(fig, "support_update_flow_sets" if sets else "support_update_flow")


@figure
def support_update_flow_sets():
    """support_update_flow with the merge candidates of docs/optimizations_demixing.md"""
    support_update_flow(sets=True)


# The 1p pipeline and the viewers


@figure
def onephoton_flow():
    """the steps of the 1p pipeline, from the raw movie to the results"""
    fig, ax = new_figure(30.6, 29.1)
    x, w = 2.0, 22.0
    bottom = flow(ax, x, 0.6, w, [
        ("the raw movie", "cpu"),
        ("motion_correct: piecewise rigid, the shifts of the highpassed\nframes, the shift mask", "kernel"),
        ("compress: the Compressor, the pixels weighted by the shift mask,\nwith the compression detrender", "kernel"),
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
    y_compress = 0.6 + 2 * 2.7 + 0.85
    y_unfiltered = 0.6 + 7 * 2.7 + 0.85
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


# docs/optimizations_compression.md: The Largest Gains


@figure
def block_memory_passes():
    """the reads and writes of the memory of the GPU for one block: masknmf's 15 operations and the 3 products"""
    fig, ax = new_figure(36, 19.4)
    left, right = 1.0, 35.0
    # masknmf: (reads, writes) of the whole block for each operation, in the order of the code
    passes = [(1, 1), (1, 0), (1, 1), (1, 1), (1, 0), (2, 1), (1, 0), (1, 1), (1, 1), (1, 1), (1, 0), (1, 0), (1, 0),
              (1, 0), (1, 0)]
    text(ax, left, 0.6, "masknmf: 15 operations on one block", size=9, ha="left", weight="bold")
    box(ax, left, 1.2, right - left, 1.2, "memory of the GPU", fill=GRAY, size=9)
    x0, w, pitch, top, h = 1.7, 1.9, 2.22, 4.8, 1.4
    for i, (reads, writes) in enumerate(passes):
        x = x0 + i * pitch
        box(ax, x, top, w, h, str(i + 1), size=9, lw=1.4)
        for r in range(reads):
            x_read = x + 0.4 + 0.45 * r
            arrow(ax, (x_read, 2.4), (x_read, top))
        if writes:
            arrow(ax, (x + w - 0.4, top), (x + w - 0.4, 2.4))
    bracket(ax, x0, x0 + 9 * pitch + w, top + h + 0.35, "1 to 10: the copy, normalization and weights", below=True)
    bracket(ax, x0 + 10 * pitch, x0 + 14 * pitch + w, top + h + 0.35, "11 to 15: products", below=True)
    text(ax, left, top + h + 2.1, "16 reads and 7 writes of the block in float32, 48 MB each: 1.1 GB", size=8.5,
         ha="left")

    y = 10.2
    text(ax, left, y, "The kernels: 3 products with one block", size=9, ha="left", weight="bold")
    box(ax, left, y + 0.6, right - left, 1.2, "memory of the GPU", fill=GRAY, size=9)
    kernels = ["block_sketch: XΩ", "block_projection: QᵀX", "block_sketch: XDᵀ"]
    top2, kw = y + 4.2, 8.6
    for i, label in enumerate(kernels):
        x = 2.6 + i * 11.0
        box(ax, x, top2, kw, h, label, size=8.5, lw=1.4)
        arrow(ax, (x + kw / 2, y + 1.8), (x + kw / 2, top2))
    text(ax, left, top2 + h + 1.0, "3 reads of the block in int16, 24 MB each: 72 MB", size=8.5, ha="left")

    ly = top2 + h + 2.6
    arrow(ax, (left + 0.3, ly - 0.55), (left + 0.3, ly + 0.55))
    text(ax, left + 0.9, ly, "reads the whole block", size=8.5, ha="left")
    arrow(ax, (left + 9.3, ly + 0.55), (left + 9.3, ly - 0.55))
    text(ax, left + 9.9, ly, "writes an array of the size of the block", size=8.5, ha="left")
    save(fig, "block_memory_passes")


@figure
def noise_pair():
    """the steps in which an invocation generates the noise of a pixel in two frames"""
    fig, ax = new_figure(23, 14.2)
    bottom = flow(ax, 1.5, 0.6, 19.0, [
        ("i = (x n_frames_padded + t) / 2, for pixel x of the block and frame t", "kernel"),
        ("h = pcg(seed ^ pcg(i)), with the seed of the block", "kernel"),
        ("u₁ and u₂, uniform in (0, 1]: from h and from pcg(h)", "kernel"),
        ("Box–Muller: radius √(−2 ln u₁), angle 2π u₂", "kernel"),
        ("radius (cos angle, sin angle): pixel x in frames t and t + 1", "kernel"),
        ("the FMAs with the values of Ω, Q or D", "kernel"),
    ], height=1.3, gap=0.75)
    flow_legend(ax, 1.5, bottom + 1.0, {"kernel": "a step in the registers of the invocation"})
    save(fig, "noise_pair")


# Registers and Local Memory


@figure
def memory_levels():
    """the memory of the GPU, the L2 cache, and the workgroup memory and registers of two workgroups"""
    fig, ax = new_figure(33, 18.4)
    left, width = 1.0, 18.0
    box(ax, left, 0.5, width, 2.3, lw=1.5)
    box(ax, left + 0.4, 0.95, width - 0.8, 1.4, "Memory of the GPU: storage buffers, scratch memory", fill=GRAY,
        size=9, weight="bold")
    box(ax, left, 3.9, width, 1.4, "L2 cache, 2 MB", fill=LIGHT, size=9, weight="bold", lw=1.5)
    arrow(ax, (left + width / 2, 3.9), (left + width / 2, 2.8), lw=1.5)
    box(ax, left, 6.4, width, 11.2, fill=LIGHT, lw=1.5)
    arrow(ax, (left + width / 2, 6.4), (left + width / 2, 5.3), lw=1.5)
    wgs = (left + 0.7, left + 9.3)
    for k, wx in enumerate(wgs):
        box(ax, wx, 7.2, 8.0, 9.4, lw=1.5)
        workgroup_memory(ax, wx + 0.5, 7.7, 7.0)
        for i in range(3):
            x = wx + 1.6 + 2.4 * i
            invocation(ax, x, 10.4)
            for r in range(4):
                box(ax, x - 0.55, 11.9 + 0.75 * r, 1.1, 0.75, fill="white", lw=0.8)
        text(ax, wx + 4.0, 17.15, f"workgroup {k}", size=8.5)
    cx = left + width + 1.4
    callout(ax, "About 80 GB/s for reads", (left + width, 1.65), (cx, 1.65), ha="left")
    callout(ax, "854 GB/s for reads that hit it", (left + width, 4.6), (cx, 4.6), ha="left")
    callout(ax, "Workgroup memory: at most 65,536\nbytes for each workgroup", (wgs[1] + 7.5, 8.0), (cx, 8.0),
            ha="left")
    callout(ax, "An invocation", (wgs[1] + 1.6 + 4.8 + 0.6, 10.4), (cx, 10.4), ha="left")
    callout(ax, "The registers of the invocation", (wgs[1] + 1.6 + 4.8 + 0.55, 13.0), (cx, 13.0), ha="left")
    save(fig, "memory_levels")


@figure
def block_sketch_registers():
    """the variables of an invocation of block_sketch that stay in registers through its loop, for its two pixels"""
    fig, ax = new_figure(37, 18.8)
    left, top, s, h, gap = 6.2, 1.6, 0.6, 0.8, 0.75
    rows = [
        ("total.first", 28, "c", "the sums of the first pixel over all frames", "white"),
        ("total.second", 28, "c", "the sums of the second pixel over all frames", "white"),
        ("sum16.first", 28, "c", "the sums of the first pixel over 1,024 frames", "white"),
        ("sum16.second", 28, "c", "the sums of the second pixel over 1,024 frames", "white"),
        ("sum.first", 28, "c", "the sums of the first pixel over 64 frames", "white"),
        ("sum.second", 28, "c", "the sums of the second pixel over 64 frames", "white"),
        ("y0: Frames", 16, "f", "the 16 normalized values of the first pixel", LIGHT),
        ("y1: Frames", 16, "f", "the 16 normalized values of the second pixel", LIGHT),
        ("next0: Words", 16, "w", "the words of the first pixel in the next 16 frames", GRAY),
        ("next1: Words", 16, "w", "the words of the second pixel in the next 16 frames", GRAY),
    ]
    for r, (name, n, field, note, fill) in enumerate(rows):
        y = top + r * (h + gap)
        text(ax, left - 0.3, y + h / 2, name, size=8, ha="right", family="monospace")
        for i in range(n):
            ax.add_patch(Rectangle((left + i * s, y), s, h, facecolor=fill, edgecolor=BLACK, lw=0.4))
        for v in range(n // 4):
            ax.add_patch(Rectangle((left + 4 * v * s, y), 4 * s, h, facecolor="none", edgecolor=BLACK, lw=1.4))
            text(ax, left + (4 * v + 2) * s, y - 0.3, f"{field}{v}", size=7, family="monospace")
        text(ax, left + 28 * s + 0.8, y + h / 2, note, size=8.5, ha="left")
    y = top + len(rows) * (h + gap) + 0.3
    text(ax, left, y, "Each small box is one 32-bit register, and a thick box is one field of a struct: a vec4.",
         size=8.5, ha="left")
    text(ax, left, y + 0.8, "These variables take 232 registers. The driver reports 240 vector registers, no spilled "
                            "registers and no scratch memory.", size=8.5, ha="left")
    save(fig, "block_sketch_registers")


@figure
def block_sketch_prefetch():
    """the loads and the FMAs of the steps of an invocation of block_sketch over time"""
    fig, ax = new_figure(35, 9.4)
    left, w, pitch, h = 5.6, 6.0, 6.5, 1.4
    loads = ["frames 0 to 15", "frames 16 to 31", "frames 32 to 47", "frames 48 to 63"]
    steps = [None, "step 0:\nframes 0 to 15", "step 1:\nframes 16 to 31", "step 2:\nframes 32 to 47"]
    ly, fy = 1.4, 4.6
    text(ax, left - 0.3, ly + h / 2, "loads", size=9, ha="right")
    text(ax, left - 0.3, fy + h / 2, "FMAs", size=9, ha="right")
    for c in range(4):
        x = left + c * pitch
        box(ax, x, ly, w, h, "the words of\n" + loads[c], fill=GRAY, size=8)
        if steps[c]:
            box(ax, x, fy, w, h, steps[c], size=8, lw=1.4)
        if c < 3:
            arrow(ax, (x + w / 2, ly + h), (x + pitch + w / 2 - 0.6, fy))
    text(ax, left + 4 * pitch + 0.3, ly + h / 2, "...", size=10, ha="left")
    text(ax, left + 4 * pitch + 0.3, fy + h / 2, "...", size=10, ha="left")
    arrow(ax, (left, 7.0), (left + 4 * pitch, 7.0))
    text(ax, left + 2 * pitch, 7.55, "time", size=8.5)
    text(ax, left, 8.6, "In step s, the invocation issues the loads of frames 16s + 16 to 16s + 31, then multiplies "
                        "frames 16s to 16s + 15, which it loaded in step s − 1.", size=8.5, ha="left")
    save(fig, "block_sketch_prefetch")


@figure
def scalar_operands():
    """the vector and scalar registers of one FMA instruction of a subgroup of block_sketch"""
    fig, ax = new_figure(34, 15.1)
    lanes = ["0", "1", "2", "3", "...", "62", "63"]
    left, w, h = 2.4, 2.0, 1.0
    text(ax, left, 0.7, "movie: the first pixel of each invocation, in frame t", size=8.5, ha="left")
    strip(ax, left, 1.3, [f"pixel {lane}" if lane != "..." else "..." for lane in lanes], w, h, size=7.5)
    wl, ww = 22.0, 2.4
    text(ax, wl, 0.7, "w: row j of Ωᵀ", size=8.5, ha="left")
    strip(ax, wl, 1.3, ["t − 1", "", "t + 1", "..."], ww, h, ["white", DARK, "white", None], size=8)
    text(ax, wl + 1.5 * ww, 1.3 + h / 2, "t", size=8, color="white")
    box(ax, 1.0, 3.6, 32.0, 9.0, lw=1.5)
    text(ax, 1.5, 4.2, "a subgroup of 64 invocations", size=8.5, ha="left")
    ry, sy = 6.0, 10.6
    for i, lane in enumerate(lanes):
        x = left + i * w
        if lane == "...":
            text(ax, x + w / 2, ry + h / 2, "...", size=9)
            text(ax, x + w / 2, sy + h / 2, "...", size=9)
            continue
        sub = lane.translate(SUBSCRIPTS)
        arrow(ax, (x + w / 2, 1.3 + h), (x + w / 2, ry))
        box(ax, x, ry, w, h, f"y{sub}", size=9)
        box(ax, x, sy, w, h, f"sum{sub}", size=8.5, lw=1.4)
        arrow(ax, (x + w / 2, ry + h), (x + w / 2, sy))
    text(ax, left + 7 * w + 0.3, ry + h / 2, "vector register: one value\nfor each invocation", size=8, ha="left")
    sx = wl + 0.5 * ww
    box(ax, sx, ry, 6.0, h, "w[j, t]", fill=DARK, size=9, color="white")
    arrow(ax, (wl + 1.5 * ww, 1.3 + h), (wl + 1.5 * ww, ry))
    text(ax, sx + 3.0, ry + h + 0.5, "scalar register: one value\nfor the subgroup", size=8)
    # the scalar operand goes to the FMAs of all invocations
    bus = 9.2
    ax.plot([sx + 3.0, sx + 3.0], [ry + h + 1.3, bus], color=BLACK, lw=1.2)
    ax.plot([left + 0.5 * w + 0.5, sx + 3.0], [bus, bus], color=BLACK, lw=1.2)
    for i, lane in enumerate(lanes):
        if lane != "...":
            x = left + i * w + w / 2 + 0.5
            arrow(ax, (x, bus), (x, sy), lw=1.0)
    text(ax, left + 7 * w + 0.3, sy + h / 2, "sum = fma(y, w[j, t], sum)", size=8.5, ha="left", family="monospace")
    text(ax, 1.0, 13.6, "Each invocation loads its own pixels. One scalar load gives w[j, t] to all 64 invocations, "
                        "and one FMA instruction computes", size=8.5, ha="left")
    text(ax, 1.0, 14.3, "the 64 products of their first pixels. A second FMA instruction computes those of their "
                        "second pixels with the same w[j, t].", size=8.5, ha="left")
    save(fig, "scalar_operands")


# Workgroup Memory


@figure
def sketch_dispatch_order():
    """the workgroups of block_sketch for 9 blocks of a 64-by-64 frame, numbered in the order of the dispatch"""
    fig, ax = new_figure(35, 11.6)
    starts = [(r, c) for r in (0, 16, 32) for c in (0, 16, 32)]
    # get_sketch_chunks: the chunks of 512 pixels, 16 rows of a block, ordered by their first row, then by column
    chunks = [(b, band) for b in range(9) for band in range(2)]
    order = sorted(range(len(chunks)), key=lambda i: (starts[chunks[i][0]][0] + 16 * chunks[i][1],
                                                      starts[chunks[i][0]][1]))
    position = {chunks[i]: n for n, i in enumerate(order)}
    left, top, w, h = 5.6, 2.4, 2.1, 2.1
    for b, (r, c) in enumerate(starts):
        text(ax, left + (b + 0.5) * w, top - 0.75, f"block {b}\n({r}, {c})", size=7.5)
    for band in range(4):
        y = top + band * h
        text(ax, left - 0.3, y + h / 2, f"rows {16 * band} to {16 * band + 15}", size=7.5, ha="right")
        for b, (r, c) in enumerate(starts):
            first = band - r // 16
            if 0 <= first < 2:
                gray = band == 1
                box(ax, left + b * w, y, w, h, str(position[(b, first)]), fill=GRAY if gray else "white", size=8.5)
            else:
                ax.add_patch(Rectangle((left + b * w, y), w, h, facecolor="none", edgecolor=BLACK, lw=0.3))
    right = left + 9 * w + 1.0
    for i, line in enumerate(["A box is a workgroup: 512 pixels, 16 rows", "of a block. Its number is its position",
                              "in the dispatch. Block (r, c) starts at", "row r and column c of the frame.", "",
                              "The gray workgroups read rows 16 to 31", "of the frame, and they run one after",
                              "the other: 3 to 8."]):
        text(ax, right, top + 0.4 + 0.75 * i, line, size=8.5, ha="left")
    save(fig, "sketch_dispatch_order")


@figure
def cell_gram_workgroup():
    """a chunk of P1 in the workgroup memory of cell_gram, and the submatrices of the Gram matrix of a block"""
    fig, ax = new_figure(36, 14.2)
    left, top, w, h = 5.0, 2.4, 0.56, 0.8
    group_columns = (1, 10, 19, 28)
    text(ax, left + 16 * w, top - 1.5, "workgroup memory: a chunk of P₁, 32 columns of its 28 rows", size=8.5)
    for k in range(32):
        if k in (0, 10, 31):
            text(ax, left + (k + 0.5) * w, top - 0.45, str(k), size=7)
    for b in range(7):
        y = top + b * h
        text(ax, left - 0.3, y + h / 2, f"rows {4 * b} to {4 * b + 3}", size=7.5, ha="right")
        for k in range(32):
            if k == 10 and b in (1, 3):
                fill = DARK
            elif k in group_columns:
                fill = GRAY
            else:
                fill = "white"
            ax.add_patch(Rectangle((left + k * w, y), w, h, facecolor=fill, edgecolor=BLACK, lw=0.4))
    ax.add_patch(Rectangle((left, top), 32 * w, 7 * h, facecolor="none", edgecolor=BLACK, lw=1.2))
    text(ax, left + 16 * w, top + 7 * h + 0.6, "A box is one vec4: 4 rows at one column.", size=8.5)

    gl, cell = 25.2, 1.25
    text(ax, gl + 3.5 * cell, top - 1.5, "P₁P₁ᵀ in submatrices of 4-by-4", size=8.5)
    numbers = {}
    for i in range(7):
        for j in range(i, 7):
            numbers[(i, j)] = len(numbers)
    for i in range(7):
        for j in range(7):
            dark = (i, j) in ((1, 3), (3, 1))
            if i <= j:
                label, fill = str(numbers[(i, j)]), DARK if dark else "white"
            else:
                label, fill = "", DARK if dark else LIGHT
            box(ax, gl + j * cell, top + i * cell - 0.6, cell, cell, label, fill=fill, size=7.5,
                color="white" if dark else BLACK)
    text(ax, gl + 3.5 * cell, top + 7 * cell - 0.1, "below the diagonal: transposed copies", size=8)
    legend(ax, left - 4.0, top + 7 * h + 1.8, GRAY, "the columns of group 1: 1, 10, 19 and 28")
    legend(ax, left - 4.0, top + 7 * h + 2.8, DARK, "read by invocation 37 for column 10, and its submatrix 9: "
                                                    "rows 4 to 7 and columns 12 to 15")
    text(ax, left - 4.0, top + 7 * h + 4.0, "The 252 invocations form 9 groups of 28. Group g takes the columns g, "
                                            "g + 9, g + 18 and, when it is less than 32, g + 27 of each chunk.",
         size=8.5, ha="left")
    text(ax, left - 4.0, top + 7 * h + 4.8, "Invocation 28g + m computes submatrix m over the columns of group g.",
         size=8.5, ha="left")
    save(fig, "cell_gram_workgroup")


# Kernel Fusion


@figure
def eager_and_fused():
    """masknmf's operations from the movie to the sketch of a block, and the one kernel block_sketch"""
    fig, ax = new_figure(36, 22.0)
    text(ax, 1.0, 0.6, "masknmf: each operation writes its result to memory", size=9, ha="left", weight="bold")
    ops = [
        ("dataset[frames, rows, cols]", "the block: 48 MB"),
        ("subset.mean(dim=0)", "the means: 1,024 values"),
        ("subset − mean", "the centered block: 48 MB"),
        ("subset ** 2", "the squares: 48 MB"),
        ("torch.sum(…, dim=0)", "1,024 values"),
        ("subset[1:] * subset[:-1]", "the lag products: 48 MB"),
        ("torch.sum(…, dim=0)", "1,024 values"),
        ("subset /= noise_std", "the normalized block: 48 MB"),
        ("subset * pixel_weighting", "the weighted block: 48 MB"),
        ("subset_weighted *= frame_weighting", "the weighted block: 48 MB"),
        ("input_matrix @ random_data", "the sketch: 1,024 × 25"),
    ]
    ox, ow, bx, bw, h, pitch, top = 1.0, 8.6, 11.0, 7.2, 1.1, 1.62, 1.4
    for i, (op, result) in enumerate(ops):
        y = top + i * pitch
        node(ax, ox, y, ow, h, op, "kernel", size=7.5)
        node(ax, bx, y, bw, h, result, "buffer", size=7.5)
        arrow(ax, (ox + ow, y + h / 2), (bx, y + h / 2))

    fx, fw = 21.2, 13.6
    text(ax, fx, 0.6, "block_sketch: one kernel, the values in registers", size=9, ha="left", weight="bold")
    node(ax, fx, top, fw, h, "the movie, int16 in tiles", "buffer", size=8)
    kt, kh = top + h + 1.0, 13.0
    box(ax, fx, kt, fw, kh, lw=1.4)
    text(ax, fx + 0.4, kt + 0.55, "an invocation: one pixel of the block", size=8, ha="left")
    steps = ["load the words of the next 16 frames", "unpack the 16 int16 values of this step",
             "(y − μ) / σ with the pixel's μ and σ,\n0 beyond the last frame",
             "FMAs of the 16 values with the 28 rows of w,\ninto sum", "every 64 frames: sum16 += sum,\n"
                                                                   "every 1,024 frames: total += sum16"]
    sx, sw, sh, sp, st = fx + 0.8, fw - 1.6, 1.3, 2.05, kt + 1.3
    arrow(ax, (fx + fw / 2, top + h), (fx + fw / 2, st))
    for i, step in enumerate(steps):
        y = st + i * sp
        box(ax, sx, y, sw, sh, step, size=8)
        if i:
            arrow(ax, (sx + sw / 2, y - sp + sh), (sx + sw / 2, y))
    loop_bottom = st + 4 * sp + sh
    ax.plot([sx + sw, sx + sw + 0.35, sx + sw + 0.35], [loop_bottom - sh / 2, loop_bottom - sh / 2, st + sh / 2],
            color=BLACK, lw=1.0)
    arrow(ax, (sx + sw + 0.35, st + sh / 2), (sx + sw, st + sh / 2))
    text(ax, sx + sw / 2, loop_bottom + 0.6, "repeated for every 16 frames", size=8)
    sketch_y = top + 10 * pitch
    node(ax, fx, sketch_y, fw, h, "the sketch: 1,024 × 28", "buffer", size=8)
    arrow(ax, (fx + fw / 2, kt + kh), (fx + fw / 2, sketch_y))
    flow_legend(ax, 1.0, top + 11 * pitch + 1.0, {"kernel": "an operation or a step of a kernel",
                                                  "buffer": "an array in memory"})
    save(fig, "eager_and_fused")


# docs/optimizations_demixing.md: The Demixing of a Pass and The Largest Gains


@figure
def demixing_model():
    """the matrices of the model U V ≈ A C + U q0 q1 with the sizes of the 2p recording, not to scale"""
    fig, ax = new_figure(32.6, 14.2)
    top, tall, rank, signals, background, wide = 2.4, 8.0, 1.6, 1.0, 1.0, 6.0

    def dense(x: float, y: float, w: float, h: float, name: str, size: float = 11):
        box(ax, x, y, w, h, name, fill=GRAY, size=size)

    def sparse(x: float, y: float, w: float, h: float, name: str, parts: list[tuple[float, float, float, float]]):
        box(ax, x, y, w, h)
        for px, py, pw, ph in parts:
            ax.add_patch(Rectangle((x + px, y + py), pw, ph, facecolor=GRAY, edgecolor="none"))
        text(ax, x + w / 2, y + h / 2, name, size=11)

    def sizes(x: float, y: float, w: float, h: float, rows: str, cols: str):
        """the number of rows left of a matrix, rotated, and the number of columns above it"""
        text(ax, x - 0.35, y + h / 2, rows, size=7.5, rotation=90)
        text(ax, x + w / 2, y - 0.4, cols, size=7.5)

    p, r, k, r_q = r"$p = 262{,}144$ pixels", r"$r = 10{,}602$", r"$k = 319$", r"$r_q = 232$"
    frames = r"$T = 11{,}796$ frames"
    # the columns of U are nonzero on the pixels of their blocks: a band of overlapping blocks
    u_parts = [(0.2 * i, 0.85 * i, 0.2, 1.7) for i in range(8)]
    # each footprint is nonzero on a few pixels
    a_parts = [(0.08, 0.9, 0.18, 0.5), (0.3, 2.6, 0.18, 0.4), (0.52, 4.1, 0.18, 0.6), (0.74, 6.3, 0.18, 0.45)]

    x = 1.0
    text(ax, x + (rank + 1.0 + wide) / 2, 0.7, r"$\mathbf{U}\mathbf{V}$: the compression of the movie", size=8.5)
    sparse(x, top, rank, tall, r"$\mathbf{U}$", u_parts)
    sizes(x, top, rank, tall, p, r)
    x += rank + 1.0
    dense(x, top, wide, rank, r"$\mathbf{V}$")
    sizes(x, top, wide, rank, r, frames)
    x += wide
    text(ax, x + 0.7, top + tall / 2, "≈", size=16)

    x += 1.8
    text(ax, x + (signals + 1.0 + wide) / 2, 0.7, r"$\mathbf{A}\mathbf{C}$: the signals", size=8.5)
    sparse(x, top, signals, tall, r"$\mathbf{A}$", a_parts)
    sizes(x, top, signals, tall, p, k)
    x += signals + 1.0
    dense(x, top, wide, signals, r"$\mathbf{C}$")
    sizes(x, top, wide, signals, k, frames)
    x += wide
    text(ax, x + 0.7, top + tall / 2, "+", size=16)

    x += 1.8
    text(ax, x + (rank + 2.0 + background + wide) / 2, 0.7, r"$\mathbf{U} q_0 q_1$: the background", size=8.5)
    sparse(x, top, rank, tall, r"$\mathbf{U}$", u_parts)
    sizes(x, top, rank, tall, p, r)
    x += rank + 1.0
    dense(x, top, background, rank, r"$q_0$", size=10)
    sizes(x, top, background, rank, r, r_q)
    x += background + 1.0
    dense(x, top, wide, background, r"$q_1$", size=10)
    sizes(x, top, wide, background, r_q, frames)

    bottom = top + tall
    text(ax, 1.0, bottom + 1.2, r"$\mathbf{U}$ is sparse: it stores 10.9 million of its 2.78 billion values, 0.39%. "
                                r"$\mathbf{A}$ is sparse: it stores 62,968 of its 83.6 million values, 0.075%.",
         size=8.5, ha="left")
    text(ax, 1.0, bottom + 2.0, r"The dense matrices, in float32: $\mathbf{V}$ 500.2 MB, $\mathbf{C}$ 15.1 MB, "
                                r"$q_0$ 9.8 MB and $q_1$ 10.9 MB.", size=8.5, ha="left")
    legend(ax, 1.0, bottom + 3.0, GRAY, "stored values: all values of a dense matrix, the values that a sparse format "
                                        "keeps, zeros included")
    save_svg_and_png(fig, "demixing_model")


@figure
def block_cell_sets():
    """
    the blocks and cells as sets of pixels at frame rows and columns 160 to 223: the block B_{160,160} and the adjacent
    block B_{160,176}, which overlap in the cells C_{160,176} and C_{176,176}, and the four blocks that contain the cell
    C_{176,176}
    """
    fig, ax = new_figure(34, 22.6)
    dashed = (0, (3, 2))
    hatch = "////"

    def cells(left: float, top: float, s: float, fills: dict):
        """the 4 × 4 cells of side s from (left, top), cell (i, j) filled with fills[(i, j)], the edges labeled"""
        for i in range(4):
            for j in range(4):
                ax.add_patch(Rectangle((left + j * s, top + i * s), s, s, facecolor=fills.get((i, j), "white"),
                                       edgecolor=BLACK, lw=0.6))
        for k in range(5):
            ax.plot([left + k * s] * 2, [top - 0.15, top], color=BLACK, lw=0.6)
            ax.plot([left - 0.15, left], [top + k * s] * 2, color=BLACK, lw=0.6)
            text(ax, left + k * s, top - 0.45, str(160 + 16 * k), size=7.5)
            text(ax, left - 0.25, top + k * s, str(160 + 16 * k), size=7.5, ha="right")

    # two adjacent blocks: the pixels of the blocks light, the cell dark, their overlap hatched, B_{160,176} dashed
    left, top, s = 4.6, 3.0, 1.8
    text(ax, 1.0, 0.6, "Two adjacent blocks and a cell", size=9.5, ha="left")
    fills = {(i, j): LIGHT for i in (0, 1) for j in (0, 1, 2)}
    fills[(1, 1)] = DARK
    cells(left, top, s, fills)
    # the 16 × 16 pixels of the cell, in lines a little darker than the cell
    for k in range(1, 16):
        ax.plot([left + s + k * s / 16] * 2, [top + s, top + 2 * s], color="#6a6a6a", lw=0.3)
        ax.plot([left + s, left + 2 * s], [top + s + k * s / 16] * 2, color="#6a6a6a", lw=0.3)
    # the overlap of the two blocks, the cells C_{160,176} and C_{176,176}
    ax.add_patch(Rectangle((left + s, top), s, 2 * s, facecolor="none", edgecolor=BLACK, lw=0, hatch=hatch))
    # the name of each cell
    for i in range(4):
        for j in range(4):
            fill = fills.get((i, j), "white")
            text(ax, left + (j + 0.5) * s, top + (i + 0.5) * s, rf"$\mathcal{{C}}_{{{160 + 16 * i},{160 + 16 * j}}}$",
                 size=7.5, color="white" if fill == DARK else BLACK,
                 bbox={"facecolor": fill, "edgecolor": "none", "pad": 1.2})
    text(ax, left + 2 * s, top - 1.15, r"frame column $n(x)$", size=8)
    text(ax, left - 1.75, top + 2 * s, r"frame row $m(x)$", size=8, rotation=90)
    # B_{160,160} on its edges, B_{160,176} dashed on the frame columns 176 and 208, and a little above and below the
    # frame rows 160 and 192, where the outline of B_{160,160} would hide it
    ax.add_patch(Rectangle((left, top), 2 * s, 2 * s, facecolor="none", edgecolor=BLACK, lw=2.4))
    ax.add_patch(Rectangle((left + s, top - 0.16), 2 * s, 2 * s + 0.32, facecolor="none", edgecolor=BLACK, lw=1.8,
                           linestyle=dashed))
    # the dimension lines of the frame columns of the two blocks and of their overlap, each label over a cell that no
    # extension line crosses: (first cell, last cell + 1, cell of the label, label, note)
    bottom = top + 4 * s
    spans = [(0, 2, 0.5, "32", r"$\mathcal{B}_{160,160}$: $n(x) = 160, \ldots, 191$"),
             (1, 3, 2.5, "32", r"$\mathcal{B}_{160,176}$: $n(x) = 176, \ldots, 207$"),
             (1, 2, 1.5, "16", r"$\mathcal{B}_{160,160} \cap \mathcal{B}_{160,176}$: $n(x) = 176, \ldots, 191$, "
                               r"$32 \times 16$ pixels")]
    for k, (j0, j1, label_j, label, note) in enumerate(spans):
        y = bottom + 1.0 + 0.95 * k
        for j in (j0, j1):
            ax.plot([left + j * s] * 2, [bottom + 0.1, y + 0.2], color=BLACK, lw=0.5, linestyle=":")
        double_arrow(ax, (left + j0 * s, y), (left + j1 * s, y))
        text(ax, left + label_j * s, y - 0.38, label, size=8)
        text(ax, left + 4 * s + 0.6, y, note, size=9.5, ha="left")
    lx, ly = left + 4 * s + 2.0, top + 0.3
    entries = [(DARK, "-", 0.6, None, r"$\mathcal{C}_{176,176}$, a cell: $16 \times 16$ pixels, $|\mathcal{C}| = 256$"),
               (LIGHT, "-", 2.4, None, r"$\mathcal{B}_{160,160}$, a block: $32 \times 32$ pixels, "
                                       r"$|\mathcal{B}| = 1{,}024$"),
               (LIGHT, dashed, 1.8, None, r"$\mathcal{B}_{160,176}$, the adjacent block to the right"),
               (LIGHT, "-", 0.6, hatch, r"$\mathcal{B}_{160,160} \cap \mathcal{B}_{160,176} = \mathcal{C}_{160,176} "
                                        r"\cup \mathcal{C}_{176,176}$"),
               ("white", "-", 0.6, None, "other pixels")]
    for k, (fill, style, lw, pattern, label) in enumerate(entries):
        y = ly + 1.3 * k
        ax.add_patch(Rectangle((lx, y - 0.35), 0.9, 0.7, facecolor=fill, edgecolor=BLACK, lw=lw, linestyle=style,
                               hatch=pattern))
        text(ax, lx + 1.3, y, label, size=9.5, ha="left")

    # the four blocks that contain the cell
    top, s = 15.9, 1.3
    text(ax, 1.0, top - 1.4, r"The four blocks that contain $\mathcal{C}_{176,176}$", size=9.5, ha="left")
    for b, (bi, bj) in enumerate([(0, 0), (0, 1), (1, 0), (1, 1)]):
        left = 2.0 + b * 8.6
        fills = {(i, j): LIGHT for i in (bi, bi + 1) for j in (bj, bj + 1)}
        fills[(1, 1)] = DARK
        cells(left, top, s, fills)
        ax.add_patch(Rectangle((left + bj * s, top + bi * s), 2 * s, 2 * s, facecolor="none", edgecolor=BLACK, lw=2.4))
        text(ax, left + 2 * s, top + 4 * s + 0.75, rf"$\mathcal{{B}}_{{{160 + 16 * bi},{160 + 16 * bj}}}$", size=10)
    save_svg_and_png(fig, "block_cell_sets")


@figure
def u_block_column():
    """
    a column l of U of the block B_{160,160}: as an image of the 512 × 512 frame, zero outside the block, the block
    enlarged, and the column as a vector of p = 262,144 rows in row-major order, not to scale, nonzero only in 32 runs
    of 32 rows, one run for each frame row of the block
    """
    fig, ax = new_figure(34, 15.2)

    def break_mark(x: float, y: float, width: float):
        """two slanted lines across a vertical strip of width from x at y: a part of the strip that is not drawn"""
        xs, ys = [x - 0.2, x + width + 0.2], [y + 0.12, y - 0.12]
        ax.fill(xs + xs[::-1], [ys[0] - 0.1, ys[1] - 0.1, ys[1] + 0.1, ys[0] + 0.1], facecolor="white",
                edgecolor="none", zorder=3)
        for d in (-0.1, 0.1):
            ax.plot(xs, [ys[0] + d, ys[1] + d], color=BLACK, lw=0.8, zorder=4)

    # the frame, to scale
    fl, ft, side = 3.0, 3.0, 8.0
    scale = side / 512
    text(ax, 1.0, 0.6, r"column $l \in \mathcal{L}_\mathcal{B}$ as a $512 \times 512$ image", size=9.5, ha="left")
    ax.add_patch(Rectangle((fl, ft), side, side, facecolor="white", edgecolor=BLACK, lw=1.0))
    bx, by, bs = fl + 160 * scale, ft + 160 * scale, 32 * scale
    ax.add_patch(Rectangle((bx, by), bs, bs, facecolor=GRAY, edgecolor=BLACK, lw=1.0))
    for v in (0, 160, 512):
        ax.plot([fl + v * scale] * 2, [ft - 0.15, ft], color=BLACK, lw=0.6)
        ax.plot([fl - 0.15, fl], [ft + v * scale] * 2, color=BLACK, lw=0.6)
        text(ax, fl + v * scale, ft - 0.45, str(v), size=7.5)
        text(ax, fl - 0.25, ft + v * scale, str(v), size=7.5, ha="right")
    text(ax, fl + side / 2, ft - 1.15, r"frame column $n(x)$", size=8)
    text(ax, fl - 1.75, ft + side / 2, r"frame row $m(x)$", size=8, rotation=90)
    text(ax, fl + 0.6 * side, ft + 0.78 * side, r"$U_{xl} = 0$ for $x \notin \mathcal{B}$", size=9.5)
    callout(ax, r"$\mathcal{B} = \mathcal{B}_{160,160}$", (bx, by + bs), (bx - 0.6, by + bs + 1.4), size=10)

    # the block, enlarged: 32 rows of 32 pixels, the rows of the runs drawn below dark
    zl, zt, zs = 15.2, 3.6, 5.6
    ph = zs / 32
    marked = (0, 1, 31)
    text(ax, zl - 1.4, 0.6, r"the block $\mathcal{B}$, enlarged", size=9.5, ha="left")
    for r in range(32):
        ax.add_patch(Rectangle((zl, zt + r * ph), zs, ph, facecolor=DARK if r in marked else GRAY, edgecolor=BLACK,
                               lw=0.3))
    ax.add_patch(Rectangle((zl, zt), zs, zs, facecolor="none", edgecolor=BLACK, lw=1.0))
    bracket(ax, zl + 0.05, zl + zs - 0.05, zt - 0.3, r"$n(x) = 160, \ldots, 191$", size=8)
    vertical_bracket(ax, zt + 0.05, zt + zs - 0.05, zl - 0.35, "$m(x) =$\n$160, \\ldots, 191$", size=8)
    ax.plot([bx + bs, zl], [by, zt], color=BLACK, lw=0.5)
    ax.plot([bx + bs, zl], [by + bs, zt + zs], color=BLACK, lw=0.5)
    text(ax, zl + zs / 2, zt + zs + 0.8, r"pixel $x$ is row $x = 512\,m(x) + n(x)$", size=8.5)

    # the column as a vector of p rows, not to scale: (the row of the block of a run or the kind of the segment, height,
    # label)
    vl, vw, vt = 24.4, 1.0, 2.6
    text(ax, vl - 1.4, 0.6, r"column $l$ as a vector of $p = 262{,}144$ rows", size=9.5, ha="left")
    segments = [("zero", 2.4, "rows 0 to 82,079: zero"),
                (0, 0.55, r"rows 82,080 to 82,111: $m(x) = 160$"),
                ("gap", 0.75, "480 rows: zero"),
                (1, 0.55, r"rows 82,592 to 82,623: $m(x) = 161$"),
                ("gap", 0.75, "480 rows: zero"),
                ("dots", 1.2, "29 more runs"),
                ("gap", 0.75, "480 rows: zero"),
                (31, 0.55, r"rows 97,952 to 97,983: $m(x) = 191$"),
                ("zero", 2.4, "rows 97,984 to 262,143: zero")]
    y = vt
    for kind, h, label in segments:
        run = not isinstance(kind, str)
        ax.add_patch(Rectangle((vl, y), vw, h, facecolor=DARK if run else "white", edgecolor=BLACK, lw=0.8))
        text(ax, vl + vw + 0.4, y + h / 2, label, size=8 if run else 7.5, ha="left")
        if kind == "dots":
            text(ax, vl + vw / 2, y + h / 2, "⋮", size=9)
        if kind in ("zero", "dots"):
            break_mark(vl, y + h / 2 + (0.35 if kind == "dots" else 0.0), vw)
        if run:
            arrow(ax, (zl + zs, zt + (kind + 0.5) * ph), (vl, y + h / 2))
        y += h
    text(ax, 1.0, y + 0.9, r"At most $|\mathcal{B}| = 1{,}024$ of the $p = 262{,}144$ rows are nonzero, 0.39%: 32 runs "
                           r"of 32 rows, one for each frame row of $\mathcal{B}$, 512 rows apart.", size=9.5, ha="left")
    text(ax, 1.0, y + 1.7, r"For $\mathcal{B} = \mathcal{B}_{160,160}$, $\mathcal{L}_\mathcal{B} = \{3{,}760, \ldots, "
                           r"3{,}779\}$: all 20 columns have this structure.", size=9.5, ha="left")
    save_svg_and_png(fig, "u_block_column")


@figure
def u_cell_tile():
    """
    the tile of the cell C_{176,176}: its 256 rows of U, 16 runs of 16 rows, are nonzero only at the 55 columns of its
    four blocks, and the submatrix U_C = U[C, L_C] holds these values. Below, the product identity: U_C times the 55
    rows Phi[L_C, :] of a matrix Phi with r rows gives the 256 rows (U Phi)[C, :]. At the bottom, the storage of the
    rows per cell and in PyTorch's CSR, to scale
    """
    fig, ax = new_figure(34, 30.2)
    # U, not to scale: the column segments (width, the number of columns of the block of the segment or None) and the
    # row segments (kind, height, label), kind "run" for 16 rows of the cell
    ul, ut = 4.9, 3.2
    cols = [(1.5, None), (1.6, "20"), (0.56, "7"), (1.5, None), (1.6, "20"), (0.64, "8"), (1.5, None)]
    rows = [("other", 2.6, ""), ("run", 0.6, "rows 90,288 to 90,303"), ("gap", 0.6, ""),
            ("run", 0.6, "rows 90,800 to 90,815"), ("gap", 0.6, ""), ("dots", 1.0, ""), ("gap", 0.6, ""),
            ("run", 0.6, "rows 97,968 to 97,983"), ("other", 2.6, "")]
    uw, uh = sum(w for w, _ in cols), sum(h for _, h, _ in rows)
    text(ax, ul, 0.6, r"$\mathbf{U}$: $p = 262{,}144$ rows, $r = 10{,}602$ columns, not to scale", size=9, ha="left")
    ax.add_patch(Rectangle((ul, ut), uw, uh, facecolor="white", edgecolor=BLACK, lw=1.0))
    y = ut
    run_centers = []
    for kind, h, label in rows:
        if kind == "run":
            x = ul
            for w, block in cols:
                ax.add_patch(Rectangle((x, y), w, h, facecolor=DARK if block else LIGHT, edgecolor=BLACK, lw=0.5))
                if not block:
                    text(ax, x + w / 2, y + h / 2, "0", size=7.5)
                x += w
            text(ax, ul - 0.25, y + h / 2, label, size=7.5, ha="right")
            run_centers.append(y + h / 2)
        elif kind == "dots":
            text(ax, ul + uw / 2, y + h / 2, "⋮", size=9)
            text(ax, ul - 1.6, y + h / 2, "⋮", size=9)
        elif kind == "other":
            text(ax, ul + uw / 2, y + h / 2, r"rows $x \notin \mathcal{C}$", size=8.5,
                 bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5})
        y += h
    # the columns of the four blocks: dotted through U, their numbers and their column indices above it
    edges = [ul]
    for w, block in cols:
        if block:
            text(ax, edges[-1] + w / 2, ut - 0.35, block, size=7.5)
            for gx in (edges[-1], edges[-1] + w):
                ax.plot([gx] * 2, [ut, ut + uh], color=BLACK, lw=0.4, linestyle=":")
        edges.append(edges[-1] + w)
    for first, last, label in [(1, 3, "3,760 to 3,786"), (4, 6, "4,145 to 4,172")]:
        bracket(ax, edges[first] + 0.03, edges[last] - 0.03, ut - 0.95, label, size=7.5)
    text(ax, ul + uw / 2, ut - 1.95, r"columns $l$", size=8)
    text(ax, ul + uw / 2, ut + uh + 0.6, r"the 256 rows of $\mathcal{C} = \mathcal{C}_{176,176}$: 16 runs of 16 rows, "
                                         r"512 rows apart", size=9.5)

    # the tile U_C: 16 groups of 16 rows, one for each frame row of the cell, and 55 columns in four groups
    tl, tt, cw, gh = 17.2, 4.4, 0.2, 0.42
    groups = [(20, r"$\mathcal{B}_{160,160}$"), (7, r"$\mathcal{B}_{160,176}$"), (20, r"$\mathcal{B}_{176,160}$"),
              (8, r"$\mathcal{B}_{176,176}$")]
    tw = 55 * cw
    text(ax, tl + tw / 2, 0.6, r"$\mathbf{U}_\mathcal{C} = \mathbf{U}[\mathcal{C}, \mathcal{L}_\mathcal{C}]$: "
                               r"$256 \times 55$", size=10)
    ax.add_patch(Rectangle((tl, tt), tw, 16 * gh, facecolor=DARK, edgecolor=BLACK, lw=1.0))
    for g in range(1, 16):
        ax.plot([tl, tl + tw], [tt + g * gh] * 2, color=BLACK, lw=0.3)
    x = tl
    for n, label in groups:
        for c in range(1, n):
            ax.plot([x + c * cw] * 2, [tt, tt + 16 * gh], color=BLACK, lw=0.15)
        ax.plot([x] * 2, [tt, tt + 16 * gh], color=BLACK, lw=1.0)
        text(ax, x + n * cw / 2, tt - 0.35, str(n), size=7.5)
        text(ax, x + n * cw / 2, tt - 1.0, label, size=9.5)
        x += n * cw
    for g, label in [(0, "rows 0 to 15, $\\mu = 0$:\n$m(x) = 176$"),
                     (15, "rows 240 to 255, $\\mu = 15$:\n$m(x) = 191$")]:
        text(ax, tl + tw + 0.3, tt + (g + 0.5) * gh, label, size=7.5, ha="left")
    text(ax, tl + tw + 1.0, tt + 8 * gh, "⋮", size=9, ha="left")
    for center, g in zip(run_centers, (0, 1, 15)):
        arrow(ax, (ul + uw + 0.1, center), (tl - 0.1, tt + (g + 0.5) * gh))
    tb = tt + 16 * gh
    text(ax, tl + tw / 2, tb + 0.7, r"$\mathcal{L}_\mathcal{C} = \{3{,}760, \ldots, 3{,}786\} \cup "
                                    r"\{4{,}145, \ldots, 4{,}172\}$, $r_\mathcal{C} = 55$", size=9.5)

    # the product identity in the order of its formula, (U Phi)[C, :] = U_C Phi[L_C, :], the rows of the three matrices
    # to scale, and Phi to the right of it, not to scale, with arrows from its rows L_C to Phi[L_C, :]
    pt = 15.6
    text(ax, 1.0, pt, r"The product identity, for a matrix $\Phi$ with $r = 10{,}602$ rows", size=9.5, ha="left")
    unit, pw, top = 0.017, 3.0, pt + 2.3
    center, below = top + 128 * unit, top + 256 * unit
    x = 2.0
    text(ax, x + 5.0, pt + 1.1, r"$(\mathbf{U}\Phi)[\mathcal{C}, :] = \mathbf{U}_\mathcal{C}\, "
                                r"\Phi[\mathcal{L}_\mathcal{C}, :]$", size=11)
    # (U Phi)[C, :], 256 rows
    ax.add_patch(Rectangle((x, top), pw, 256 * unit, facecolor=GRAY, edgecolor=BLACK, lw=1.0))
    text(ax, x + pw / 2, below + 0.5, r"$(\mathbf{U}\Phi)[\mathcal{C}, :]$", size=9.5)
    text(ax, x + pw / 2, below + 1.2, "256 rows", size=8)
    x += pw
    text(ax, x + 0.7, center, "=", size=12)
    x += 1.4
    # U_C, 256 × 55, with its four groups of columns
    ax.add_patch(Rectangle((x, top), 55 * unit, 256 * unit, facecolor=DARK, edgecolor=BLACK, lw=1.0))
    gx = x
    for n, _ in groups[:-1]:
        gx += n * unit
        ax.plot([gx] * 2, [top, below], color=BLACK, lw=0.5)
    text(ax, x + 55 * unit / 2, below + 0.5, r"$\mathbf{U}_\mathcal{C}$", size=9.5)
    text(ax, x + 55 * unit / 2, below + 1.2, r"$256 \times 55$", size=8)
    x += 55 * unit
    text(ax, x + 0.7, center, "×", size=12)
    x += 1.4
    # Phi[L_C, :], 55 rows: the 27 rows of B_{160,160} and B_{160,176}, then the 28 rows of B_{176,160} and B_{176,176}
    bt = center - 27.5 * unit
    ax.add_patch(Rectangle((x, bt), pw, 55 * unit, facecolor=DARK, edgecolor=BLACK, lw=1.0))
    ax.plot([x, x + pw], [bt + 27 * unit] * 2, color=BLACK, lw=0.5)
    text(ax, x + pw / 2, below + 0.5, r"$\Phi[\mathcal{L}_\mathcal{C}, :]$", size=9.5)
    text(ax, x + pw / 2, below + 1.2, "55 rows", size=8)
    targets, bx = [bt + 13.5 * unit, bt + 41 * unit], x + pw
    # Phi, not to scale: (kind, height, label), the rows L_C dark
    fx, fw, ft = 16.6, 1.0, pt + 1.7
    text(ax, fx - 0.4, pt + 1.1, r"$\Phi$: $r = 10{,}602$ rows, not to scale", size=8.5, ha="left")
    segments = [("other", 1.8, "rows 0 to 3,759"), ("run", 0.45, "rows 3,760 to 3,786"),
                ("other", 0.9, "rows 3,787 to 4,144"), ("run", 0.45, "rows 4,145 to 4,172"),
                ("other", 2.4, "rows 4,173 to 10,601")]
    y = ft
    for kind, h, label in segments:
        run = kind == "run"
        ax.add_patch(Rectangle((fx, y), fw, h, facecolor=DARK if run else "white", edgecolor=BLACK, lw=0.8))
        text(ax, fx + fw + 0.35, y + h / 2, label, size=8 if run else 7.5, ha="left")
        if run:
            arrow(ax, (fx - 0.05, y + h / 2), (bx + 0.1, targets.pop(0)))
        y += h
    text(ax, fx + fw + 6.6, (ft + y) / 2 - 0.4, "The product reads only the 55 rows $\\mathcal{L}_\\mathcal{C}$ of "
                                               "$\\Phi$,\nand none of its other 10,547 rows.", size=8.5, ha="left")

    # the storage of the 256 rows, to scale: (name, parts as (bytes, label, fill), total)
    sy, bl, bh, per_unit = 25.6, 6.6, 1.0, 7600
    text(ax, 1.0, sy - 0.9, r"The storage of the 256 rows of $\mathcal{C}_{176,176}$, to scale", size=9.5, ha="left")
    bars = [("fastophys, per cell", [(56320, r"$\mathbf{U}_\mathcal{C}$: 55 columns of 256 float32", DARK),
                                     (220, "", BLACK)], "56,540 bytes"),
            ("masknmf, PyTorch CSR", [(56320, "values: 14,080 float32", DARK),
                                      (112640, r"column indices: $\mathcal{L}_\mathcal{C}$ in each of 256 rows, int64",
                                       GRAY),
                                      (2048, "", "white")], "171,008 bytes")]
    for k, (name, parts, total) in enumerate(bars):
        y = sy + k * 1.9
        text(ax, bl - 0.3, y + bh / 2, name, size=8.5, ha="right")
        x = bl
        for n_bytes, label, fill in parts:
            w = max(n_bytes / per_unit, 0.12)
            box(ax, x, y, w, bh, label, fill=fill, size=9.5, color="white" if fill == DARK else BLACK, lw=0.8)
            x += w
        text(ax, x + 0.3, y + bh / 2, total, size=8.5, ha="left")
    callout(ax, r"$\mathcal{L}_\mathcal{C}$: 55 uint32", (bl + 56320 / per_unit + 0.06, sy + bh),
            (bl + 56320 / per_unit + 2.6, sy + bh + 0.5), size=9.5)
    end = bl + (56320 + 112640) / per_unit
    callout(ax, "row starts: 256 int64", (end + 0.13, sy + 1.9 + bh), (end - 1.2, sy + 1.9 + bh + 0.75), size=8.5)
    save_svg_and_png(fig, "u_cell_tile")


@figure
def tile_column_vec4s_sets():
    """
    tile_column_vec4s in the notation of docs/optimizations_demixing.md: the 64 vec4s of a tile column U[C, l] on the
    16 × 16 pixels of the cell C = C_{m0 n0}, vec4 kappa in frame row m0 + floor(kappa / 4) from frame column
    n0 + 4 (kappa mod 4)
    """
    fig, ax = new_figure(30.8, 15.0)
    left, top, s = 3.6, 2.4, 0.75
    text(ax, left + 8 * s, 0.5, r"frame column $n(x)$", size=8)
    text(ax, 1.2, top + 8 * s, r"frame row $m(x)$", size=8, rotation=90)
    for c in range(0, 16, 4):
        first = r"$n_0$" if c == 0 else rf"$n_0 + {c}$"
        text(ax, left + (c + 2) * s, top - 0.7, f"{first} to\n" + rf"$n_0 + {c + 3}$", size=7.5)
    for row in range(16):
        y = top + row * s
        text(ax, left - 0.3, y + s / 2, r"$m_0$" if row == 0 else rf"$m_0 + {row}$", size=7.5, ha="right")
        for g in range(4):
            kappa = 4 * row + g
            x = left + 4 * g * s
            box(ax, x, y, 4 * s, s, str(kappa), fill=DARK if kappa == 5 else "white", size=8,
                color="white" if kappa == 5 else BLACK, lw=1.0)
            # the 4 pixels of the vec4
            for i in range(1, 4):
                ax.plot([x + i * s] * 2, [y + s - 0.1, y + s], color=BLACK, lw=0.4)
    right = left + 16 * s + 1.2
    lines = [r"$\mathbf{U}[\mathcal{C}, l]$: the 256 values of column $l$ at the pixels",
             r"of $\mathcal{C} = \mathcal{C}_{m_0 n_0}$, in increasing order of the pixels.",
             "",
             r"Box $\kappa$ is vec4 $\kappa$: the values $4\kappa$ to $4\kappa + 3$. Their 4 pixels",
             r"are in frame row $m_0 + \lfloor \kappa/4 \rfloor$, from frame column "
             r"$n_0 + 4\,(\kappa\ \mathrm{mod}\ 4)$.",
             "",
             r"Vec4 5, dark: the values 20 to 23, in frame row $m_0 + 1$",
             r"and the frame columns $n_0 + 4$ to $n_0 + 7$."]
    for i, line in enumerate(lines):
        text(ax, right, top + 0.4 + 0.8 * i, line, size=8.5, ha="left")
    save_svg_and_png(fig, "tile_column_vec4s_sets")


@figure
def cell_spmm_tiles_sets():
    """
    a workgroup of cell_spmm in the notation of docs/optimizations_demixing.md, for the cell C = C_{176,176} and a set
    F of 8 columns of Phi: the 55 × 8 values Phi[L_C, F] in workgroup memory, the 55 tile columns U[C, l], and the 32
    sums of invocation kappa, which reads vec4 kappa of each tile column
    """
    fig, ax = new_figure(34, 17.6)
    top, h = 2.6, 0.75
    # the rows (lambda, l_lambda) of L_C = {3,760, ..., 3,786} ∪ {4,145, ..., 4,172}, None for the rows not drawn
    rows = [(0, 3760), (1, 3761), None, (26, 3786), (27, 4145), None, (54, 4172)]

    # Phi[L_C, F] in workgroup memory: 8 values, 2 vec4s, for each row l
    left, vw = 5.4, 0.75
    text(ax, left + 4 * vw, 0.7, r"$\Phi[\mathcal{L}_\mathcal{C}, \mathcal{F}]$ in workgroup memory for "
                                 r"$\mathcal{C} = \mathcal{C}_{176,176}$: 55 rows of 8 values", size=8.5)
    bracket(ax, left + 0.05, left + 8 * vw - 0.05, top - 0.3, r"$\mathcal{F}$: 8 columns of $\Phi$", size=8)
    # the 55 tile columns U[C, l]: 64 vec4s each
    tl, tw = 21.4, 2.2
    vec4s = ["vec4 0", "⋯", r"vec4 $\kappa$", "⋯", "vec4 63"]
    text(ax, tl + 2.5 * tw, 0.7, r"the 55 tile columns $\mathbf{U}[\mathcal{C}, l]$: 64 vec4s, 1 KB each", size=8.5)
    for c, label in enumerate(vec4s):
        text(ax, tl + (c + 0.5) * tw, top - 0.45, label, size=8)
    for r, row in enumerate(rows):
        y = top + r * h
        if row is None:
            for x in (left + 4 * vw, tl + 2.5 * tw):
                text(ax, x, y + h / 2, "⋮", size=9)
            continue
        lam, l = row
        number = f"{l:,}".replace(",", "{,}")
        text(ax, left - 0.3, y + h / 2, rf"row $l_{{{lam}}} = {number}$", size=8, ha="right")
        for v in range(8):
            ax.add_patch(Rectangle((left + v * vw, y), vw, h, facecolor=GRAY, edgecolor=BLACK, lw=0.4))
        for g in range(2):
            ax.add_patch(Rectangle((left + 4 * g * vw, y), 4 * vw, h, facecolor="none", edgecolor=BLACK, lw=1.2))
        text(ax, tl - 0.3, y + h / 2, rf"$\mathbf{{U}}[\mathcal{{C}}, l_{{{lam}}}]$", size=8, ha="right")
        for c, label in enumerate(vec4s):
            if label == "⋯":
                text(ax, tl + (c + 0.5) * tw, y + h / 2, "⋯", size=8)
                continue
            box(ax, tl + c * tw, y, tw, h, fill=DARK if c == 2 else "white", lw=0.8)
            # the 4 values of the vec4
            for i in range(1, 4):
                ax.plot([tl + c * tw + i * tw / 4] * 2, [y + h - 0.1, y + h], color=BLACK, lw=0.4)

    # invocation kappa: the outer product of its 4 values U_xl and the 8 values Phi[l, F], added to its 32 sums
    gx, gy, s = 14.0, 10.6, 0.6
    bottom = top + len(rows) * h
    for v in range(8):
        ax.add_patch(Rectangle((gx + v * s, gy - 1.0), s, s, facecolor=GRAY, edgecolor=BLACK, lw=0.4))
    text(ax, gx - 0.3, gy - 0.7, r"$\Phi[l, \mathcal{F}]$", size=8.5, ha="right")
    arrow(ax, (left + 4 * vw, bottom + 0.1), (gx + 4 * s, gy - 1.05))
    for i in range(4):
        ax.add_patch(Rectangle((gx + 8 * s + 0.4, gy + i * s), s, s, facecolor=DARK, edgecolor=BLACK, lw=0.4))
        for v in range(8):
            ax.add_patch(Rectangle((gx + v * s, gy + i * s), s, s, facecolor="white", edgecolor=BLACK, lw=0.4))
    ax.add_patch(Rectangle((gx, gy), 8 * s, 4 * s, facecolor="none", edgecolor=BLACK, lw=1.2))
    text(ax, gx + 9 * s + 0.7, gy + 2 * s, r"$U_{xl}$ at its 4 pixels $x$", size=8.5, ha="left")
    arrow(ax, (tl + 2.5 * tw, bottom + 0.1), (gx + 8.5 * s + 0.4, gy - 0.05))
    invocation(ax, gx - 1.3, gy + 2 * s, r"$\kappa$")
    text(ax, gx - 2.2, gy + 2 * s, "invocation", size=8.5, ha="right")
    text(ax, gx + 4 * s, gy + 4 * s + 0.55, r"its 32 sums $(\mathbf{U}\Phi)[x, \mathcal{F}]$, in registers", size=8.5)

    y = gy + 4 * s + 1.7
    legend(ax, 1.4, y, GRAY, r"the workgroup copies these values of $\Phi$ once, and all 64 invocations read them")
    legend(ax, 1.4, y + 1.0, DARK, r"invocation $\kappa$ reads vec4 $\kappa$ of each tile column")
    text(ax, 1.4, y + 2.0, r"For each $l \in \mathcal{L}_\mathcal{C}$, invocation $\kappa$ adds $U_{xl}\, "
                           r"\Phi[l, \mathcal{F}]$ to the 8 sums of each of its 4 pixels $x$: 32 multiply-adds.",
         size=8.5, ha="left")
    save_svg_and_png(fig, "cell_spmm_tiles_sets")


@figure
def signal_supports_sets():
    """signal_supports in the notation of docs/optimizations_demixing.md: frame row 0 of C_{0,0} and of C_{0,16}"""
    signal_supports((r"frame row 0 of $\mathcal{C}_{0,0}$", r"frame row 0 of $\mathcal{C}_{0,16}$"),
                    r"The pixels 0 to 31 of frame row 0. The dark pixels of signal $i$ are its support "
                    r"$\mathcal{S}_i$.", 7.5, "signal_supports_sets", save_svg_and_png)


@figure
def signal_entries_sets():
    """
    signal_entries in the notation of docs/optimizations_demixing.md: the entries (x, i) of the example in a_pixels and
    a_values, signal after signal, and in pixel_entries and pixel_signals, pixel after pixel
    """
    fig, ax = new_figure(33, 12.4)
    left, w, h = 5.8, 2.9, 0.95
    shade = {0: "white", 1: LIGHT, 2: GRAY}
    # the entries (x, i) in the order of a_values, signal after signal
    entries = [(5, 0), (6, 0), (9, 0), (6, 1), (7, 1), (20, 2), (21, 2), (22, 2), (23, 2)]

    def row(y: float, name: str, labels: list[str], signals: list[int]):
        text(ax, left - 0.3, y + h / 2, name, size=8, ha="right")
        for e, (label, i) in enumerate(zip(labels, signals)):
            box(ax, left + e * w, y, w, h, label, fill=shade[i], size=8)

    text(ax, 1.0, 0.6, "CSC: the entries signal after signal", size=9, ha="left")
    y = 1.9
    text(ax, left - 0.3, y - 0.4, "position", size=8, ha="right")
    for e in range(9):
        text(ax, left + (e + 0.5) * w, y - 0.4, str(e), size=7.5)
    signals = [i for _, i in entries]
    row(y, "a_pixels", [str(x) for x, _ in entries], signals)
    row(y + h, "a_values", [rf"$a_{{{x},{i}}}$" for x, i in entries], signals)
    for i, (first, count) in enumerate([(0, 3), (3, 2), (5, 4)]):
        bracket(ax, left + first * w + 0.05, left + (first + count) * w - 0.05, y + 2 * h + 0.35,
                f"signal {i}, from a_ptr[{i}] = {first}", below=True, size=7.5)

    text(ax, 1.0, 5.6, "CSR order: the same entries pixel after pixel", size=9, ha="left")
    y = 7.2
    # the positions of the entries in a_values, pixel after pixel
    by_pixel = sorted(range(9), key=lambda e: (entries[e][0], e))
    signals = [entries[e][1] for e in by_pixel]
    row(y, "pixel_entries", [str(e) for e in by_pixel], signals)
    row(y + h, "pixel_signals", [str(i) for i in signals], signals)
    first = 0
    for x in sorted({x for x, _ in entries}):
        count = sum(1 for e in by_pixel if entries[e][0] == x)
        bracket(ax, left + first * w + 0.05, left + (first + count) * w - 0.05, y - 0.35, f"pixel {x}", size=7.5)
        first += count
    text(ax, 1.0, y + 2 * h + 0.65, "pixel_entries holds the position of each entry in a_values, and pixel_signals "
                                    "holds its signal.", size=8.5, ha="left")
    for i in range(3):
        legend(ax, left + i * 9.0, y + 2 * h + 1.9, shade[i], f"an entry of signal {i}")
    save_svg_and_png(fig, "signal_entries_sets")


@figure
def signal_pairs_sets():
    """signal_pairs in the notation of docs/optimizations_demixing.md: the pairs (i, B) and the positions in diff"""
    signal_pairs((r"pair $(0, \mathcal{B}_{0,0})$", r"pair $(1, \mathcal{B}_{0,0})$", r"pair $(2, \mathcal{B}_{0,0})$",
                  r"pair $(2, \mathcal{B}_{0,16})$"),
                 ("positions 0 to 19", "positions 20 to 39", "positions 40 to 59", "positions 60 to 79"),
                 r"pair_value_offsets holds the position $o_{i\mathcal{B}}$ of the first value of each pair in diff: "
                 r"0, 20, 40 and 60. This example has $|\mathcal{L}_\mathcal{B}| = 20$ for each block.",
                 "signal_pairs_sets", save_svg_and_png)


@figure
def demixing_pass():
    """
    the steps of a pass of the demixing: the iterations, the updates of the supports, and the end of the pass, its last
    steps and its outputs
    """
    fig, ax = new_figure(30, 18.0)
    x, w, gap = 2.0, 20.0, 1.0
    # (label, height)
    steps = [(r"the update of the background: $q_0$ and $q_1$", 1.6),
             (r"the spatial update: the footprints, $\mathbf{A}$", 1.6),
             (r"the temporal update: the traces, $\mathbf{C}$", 1.6),
             ("every 4 iterations, the update of the supports: the merge test and the merges,\n"
              "the deletion test, the mask expansion", 1.6),
             ("after the last iteration:\nthe deletion of the small islands of the footprints,\n"
              "one more update of the background and of the traces,\n"
              "the move of a part of the background into the traces", 2.6),
             ("the outputs of the pass:\nthe residual correlation images, the background images, the local correlation "
              "image", 1.6)]
    y, middles = 0.6, []
    for i, (label, height) in enumerate(steps):
        if i:
            arrow(ax, (x + w / 2, y - gap), (x + w / 2, y))
        node(ax, x, y, w, height, label)
        middles.append(y + height / 2)
        y += height + gap
    # the loop from the update of the supports back to the update of the background
    ax.plot([x + w, x + w + 2.5, x + w + 2.5], [middles[3], middles[3], middles[0]], color=BLACK, lw=1.0)
    arrow(ax, (x + w + 2.5, middles[0]), (x + w, middles[0]))
    text(ax, x + w + 2.8, (middles[0] + middles[3]) / 2, "the next\niteration,\n40 in a pass", size=8, ha="left")
    text(ax, x, y, "Each box is a step of masknmf's DemixingState.demix and of Demixer.demix.", size=8.5, ha="left")
    save_svg_and_png(fig, "demixing_pass")


@figure
def spatial_sampled_products():
    """
    the values of V C^T that masknmf computes and the values that the spatial update uses, for 4 blocks B with
    |L_B| = 4, the rows 0 to 15, and 6 signals
    """
    fig, ax = new_figure(35, 17.9)
    # the blocks that the support of each signal meets
    meets = {0: (0, 1), 1: (1,), 2: (1, 2), 3: (2,), 4: (2, 3), 5: (3,)}
    w, h, top = 1.15, 0.6, 3.4
    panels = [(8.4, r"masknmf: all values of $\mathbf{V}\mathbf{C}^\mathsf{T}$"),
              (25.0, r"the spatial update: the rows $l \in \mathcal{L}_i$ of each column $i$")]
    for panel, (left, title) in enumerate(panels):
        text(ax, left + 3 * w, top - 2.4, title, size=9)
        text(ax, left + 3 * w, top - 1.3, r"column $i$", size=8)
        for i in range(6):
            text(ax, left + (i + 0.5) * w, top - 0.55, str(i), size=8)
        text(ax, left - 0.55, top - 0.55, r"rows $l$", size=8, ha="right")
        for row in range(16):
            b = row // 4
            y = top + row * h + 0.25 * b
            for i in range(6):
                used = panel == 0 or b in meets[i]
                ax.add_patch(Rectangle((left + i * w, y), w, h, facecolor=GRAY if used else "white", edgecolor=BLACK,
                                       lw=0.5))
        for b in range(4):
            y0 = top + 4 * b * h + 0.25 * b
            vertical_bracket(ax, y0 + 0.05, y0 + 4 * h - 0.05, left - 0.3,
                             rf"$\mathcal{{L}}_\mathcal{{B}} = \{{{4 * b}, \ldots, {4 * b + 3}\}}$", size=8)
    bottom = top + 16 * h + 0.75
    text(ax, 1.0, bottom + 1.0, r"$\mathcal{S}_2$ meets the blocks with $\mathcal{L}_\mathcal{B} = \{4, \ldots, 7\}$ "
                                r"and $\{8, \ldots, 11\}$, so $\mathcal{L}_2 = \{4, \ldots, 11\}$.", size=9, ha="left")
    text(ax, 1.0, bottom + 1.9, r"For the recording: masknmf computes all $rk = 3{,}382{,}038$ values, 79.8 GFLOP. "
                                r"The update uses 42,339 values, 1.0 GFLOP.", size=9, ha="left")
    legend(ax, 1.0, bottom + 3.1, GRAY, r"a value that masknmf computes or that the spatial update uses: "
                                        r"$(\mathbf{V}\mathbf{C}^\mathsf{T})_{li} = \mathbf{V}[l, :]\, c_i$, "
                                        r"a dot product over the $T$ frames")
    save_svg_and_png(fig, "spatial_sampled_products")


# Registers and Local Memory


@figure
def spatial_hals_diff_registers():
    """the variables of an invocation of spatial_hals_diff that stay in registers through its loop over the chunks"""
    fig, ax = new_figure(35, 12.6)
    s, h = 0.45, 0.62
    # the register tile: 4 rows of V by 4 traces, a vec4 of sums each
    left, top = 4.6, 2.4
    text(ax, left + 8 * s + 0.6, top - 1.6, "acc: RegisterTile", size=8.5, family="monospace")
    for c in range(4):
        text(ax, left + (c * 4 + 2) * s + c * 0.3, top - 0.55, f"trace\n4sq + {c}", size=6.5)
    for r in range(4):
        y = top + r * (h + 0.35)
        text(ax, left - 0.3, y + h / 2, f"row 4rq + {r}", size=7, ha="right")
        for c in range(4):
            x0 = left + c * (4 * s + 0.3)
            for i in range(4):
                ax.add_patch(Rectangle((x0 + i * s, y), s, h, facecolor="white", edgecolor=BLACK, lw=0.4))
            ax.add_patch(Rectangle((x0, y), 4 * s, h, facecolor="none", edgecolor=BLACK, lw=1.4))
            text(ax, x0 + 2 * s, y + h + 0.17, f"a{r}{c}", size=5.5, family="monospace")
    text(ax, left + 8 * s + 0.45, top + 4 * (h + 0.35) + 0.8, "64 sums: 4 rows of V by 4 traces,\n"
                                                              "a vec4 of frames each", size=8)
    # the other variables, one strip each, the name and what it holds above the strip
    rx, ry = 17.0, 1.6
    rows = [
        ("staged: Staged", 32, 4, "the vec4s of the next chunk that the invocation stages", LIGHT),
        ("sums0 to sums3", 16, 4, "the sums over up to 16 chunks", "white"),
        ("totals0 to totals3", 16, 4, "the sums over the blocks of 16 chunks", "white"),
        ("rows: StagedRows", 8, 1, "the rows of V or c of the staged vec4s", GRAY),
    ]
    for k, (name, n, group, note, fill) in enumerate(rows):
        y = ry + k * 2.0
        text(ax, rx, y - 0.4, name, size=8, ha="left", family="monospace")
        text(ax, rx + 0.25 * len(name) + 0.6, y - 0.4, note, size=8, ha="left")
        for i in range(n):
            ax.add_patch(Rectangle((rx + i * s, y), s, h, facecolor=fill, edgecolor=BLACK, lw=0.4))
        if group > 1:
            for v in range(n // group):
                ax.add_patch(Rectangle((rx + group * v * s, y), group * s, h, facecolor="none", edgecolor=BLACK,
                                       lw=1.4))
    y = 9.8
    text(ax, 1.0, y, "Each small box is one 32-bit register, and a thick box a vec4. These variables take 136 "
                     "registers, and each step reads 8 vec4s", size=8.5, ha="left")
    text(ax, 1.0, y + 0.8, "from workgroup memory into 32 more. The driver reports 168 vector registers, no spilled "
                           "registers and no scratch memory.", size=8.5, ha="left")
    save(fig, "spatial_hals_diff_registers")


@figure
def diff_chunk_steps():
    """the loads, stores to workgroup memory and FMAs of the chunks of a workgroup of spatial_hals_diff over time"""
    fig, ax = new_figure(35, 11.0)
    left, h = 7.6, 1.2
    lanes = [("loads into\nregisters", 1.2), ("stores into\nworkgroup memory", 3.6),
             ("FMAs from\nworkgroup memory", 6.0)]
    for label, y in lanes:
        text(ax, left - 0.4, y + h / 2, label, size=8, ha="right")
    # one period per chunk: a store, a barrier, the FMAs while the next chunk loads, a barrier
    store_w, fma_w, gap = 2.6, 4.6, 0.5
    x = left
    box(ax, x, 1.2, store_w, h, "chunk 0", fill=GRAY, size=8)
    x += store_w + 0.2
    for k in range(3):
        box(ax, x, 3.6, store_w, h, f"store\nchunk {k}", size=7.5)
        if k == 0:
            arrow(ax, (x - 0.2 - store_w / 2, 1.2 + h), (x + store_w / 2 - 0.4, 3.6))
        bx = x + store_w + gap / 2
        ax.plot([bx, bx], [0.6, 7.8], color=BLACK, lw=0.8, linestyle=":")
        fx = x + store_w + gap
        box(ax, fx, 6.0, fma_w, h, f"chunk {k}", size=8, lw=1.4)
        arrow(ax, (x + store_w / 2, 3.6 + h), (fx + 0.6, 6.0))
        box(ax, fx, 1.2, fma_w, h, f"chunk {k + 1}", fill=GRAY, size=8)
        bx2 = fx + fma_w + gap / 2
        ax.plot([bx2, bx2], [0.6, 7.8], color=BLACK, lw=0.8, linestyle=":")
        if k < 2:
            arrow(ax, (fx + fma_w - 0.6, 1.2 + h), (bx2 + gap / 2 + 0.6, 3.6))
        x = fx + fma_w + gap
    text(ax, x + 0.2, 3.6 + h / 2, "...", size=10, ha="left")
    arrow(ax, (left, 8.4), (x, 8.4))
    text(ax, (left + x) / 2, 8.95, "time", size=8.5)
    text(ax, 1.0, 10.1, "A chunk is 32 frames of the work item's rows of V and traces. The dotted lines are the "
                        "workgroupBarriers. The loads of chunk k + 1 are in flight during the FMAs of chunk k.",
         size=8.5, ha="left")
    save(fig, "diff_chunk_steps")


@figure
def partials_scalar_weights():
    """the registers of one column of a work item of temporal_hals_partials: V per invocation, the weights shared"""
    fig, ax = new_figure(35, 15.0)
    lanes = ["0", "1", "2", "...", "255"]
    left, w, h = 2.4, 3.0, 1.0
    text(ax, left, 0.7, "V: row l of the work item, two frames per invocation", size=8.5, ha="left")
    frames = ["frames 0, 1", "frames 2, 3", "frames 4, 5", "...", "frames 510, 511"]
    strip(ax, left, 1.3, frames, w, h, size=7.5)
    wl, ww = 21.4, 1.5
    weights = ["w₀", "w₁", "...", "w₁₅", "w₁₆", "...", "w₃₁"]
    text(ax, wl, 0.7, "w: the 32 weights of column l, two slabs", size=8.5, ha="left")
    strip(ax, wl, 1.3, ["" if label != "..." else "..." for label in weights], ww, h,
          [None if label == "..." else DARK for label in weights])
    for i, label in enumerate(weights):
        if label != "...":
            text(ax, wl + (i + 0.5) * ww, 1.3 + h / 2, label, size=8, color="white")
    box(ax, 1.0, 3.6, 32.4, 9.6, lw=1.5)
    text(ax, 1.5, 4.2, "a workgroup of 256 invocations", size=8.5, ha="left")
    vy, ay = 6.0, 9.8
    for i, lane in enumerate(lanes):
        x = left + i * w
        if lane == "...":
            text(ax, x + w / 2, vy + h / 2, "...", size=9)
            text(ax, x + w / 2, ay + 0.8, "...", size=9)
            continue
        sub = lane.translate(SUBSCRIPTS)
        arrow(ax, (x + w / 2, 1.3 + h), (x + w / 2, vy))
        box(ax, x, vy, w, h, f"v{sub}: vec2", size=8)
        box(ax, x, ay, w, 1.6, f"acc0 to acc31\nof invocation {lane}", size=7.5, lw=1.4)
        arrow(ax, (x + w / 2, vy + h), (x + w / 2, ay))
    text(ax, left + 5 * w + 0.3, vy + h / 2, "vector register:\none vec2 for each\ninvocation", size=8, ha="left")
    sx, sw = wl, 7 * ww
    box(ax, sx, vy, sw, h, "w₀ to w₃₁", fill=DARK, size=9, color="white")
    arrow(ax, (wl + 0.5 * ww, 1.3 + h), (wl + 0.5 * ww, vy))
    arrow(ax, (wl + 6.5 * ww, 1.3 + h), (wl + 6.5 * ww, vy))
    text(ax, sx + sw / 2, vy + h + 0.55, "scalar registers: the same\nweights for all invocations", size=8)
    bus = 8.6
    ax.plot([sx + sw / 2, sx + sw / 2], [vy + h + 1.3, bus], color=BLACK, lw=1.2)
    ax.plot([left + 0.5 * w + 0.6, sx + sw / 2], [bus, bus], color=BLACK, lw=1.2)
    for i, lane in enumerate(lanes):
        if lane != "...":
            x = left + i * w + w / 2 + 0.6
            arrow(ax, (x, bus), (x, ay), lw=1.0)
    text(ax, left + 5 * w + 0.3, ay + 0.8, "for each signal s:\nacc_s = fma(vec2(w_s), v, acc_s)",
         size=8.5, ha="left", family="monospace")
    text(ax, 1.0, 14.1, "For each column l of the work item, each invocation loads its two frames of row l of V and "
                        "performs 32 FMAs on vec2s, one for each signal.", size=8.5, ha="left")
    save(fig, "partials_scalar_weights")


# Kernel Fusion


@figure
def temporal_group_fusion():
    """masknmf's operations for a group of the temporal update, and the kernel temporal_hals"""
    fig, ax = new_figure(34, 18.9)
    text(ax, 1.0, 0.6, r"masknmf: a group $\mathcal{G}$, in a Python loop", size=9, ha="left", weight="bold")
    ops = [
        ("csr_index_select_rows(ata, group)",
         "$(\\mathbf{A}^\\mathsf{T}\\mathbf{A})[\\mathcal{G}, :]$, and\nthe CPU waits for the GPU"),
        ("torch.sparse.mm(a_ia, c.t())", r"$|\mathcal{G}| \times T$"),
        ("torch.index_select(c, 1, group)", r"$T \times |\mathcal{G}|$"),
        ("torch.index_select(cumulator, 0, group)", r"$|\mathcal{G}| \times T$"),
        ("… − a_iaC", r"$|\mathcal{G}| \times T$"),
        ("… / diagonals", r"$|\mathcal{G}| \times T$"),
        ("curr_trace += (…).t()", r"$T \times |\mathcal{G}|$, in place"),
        ("ReLU", r"$T \times |\mathcal{G}|$"),
        ("c[:, group] = curr_trace", r"$\mathbf{C}^\mathsf{T}[:, \mathcal{G}]$"),
    ]
    ox, ow, bx, bw, h, pitch, top = 1.0, 9.4, 11.4, 6.6, 1.2, 1.7, 1.4
    for i, (op, result) in enumerate(ops):
        y = top + i * pitch
        node(ax, ox, y, ow, h, op, "kernel", size=8)
        node(ax, bx, y, bw, h, result, "buffer", size=8)
        arrow(ax, (ox + ow, y + h / 2), (bx, y + h / 2))

    fx, fw = 19.4, 13.6
    text(ax, fx, 0.6, r"temporal_hals: one dispatch for the group $\mathcal{G}$", size=9, ha="left", weight="bold")
    node(ax, fx, top, fw, 1.7, "$c_i$, the traces $c_j$ of the neighbors $j \\in \\mathcal{N}(i)$, the partial rows "
                               "$z_{i\\mathcal{P}}$,\nthe background term $a_i^\\mathsf{T}\\mathbf{U} q_0 q_1$",
         "buffer", size=8)
    kt, kh = top + 2.7, 9.9
    box(ax, fx, kt, fw, kh, lw=1.4)
    # left of the arrow into the first step
    text(ax, fx + 0.4, kt + 0.8, "an invocation: 4 frames $t$\nof one trace $c_i$, $i \\in \\mathcal{G}$", size=8,
         ha="left")
    # the steps of the update: (label, height)
    steps = [("the sum of the partial rows: $(a_i^\\mathsf{T}\\mathbf{U}\\mathbf{V})_t = "
              "∑_\\mathcal{P}\\, (z_{i\\mathcal{P}})_t$", 1.4),
             ("minus the background term $(a_i^\\mathsf{T}\\mathbf{U} q_0 q_1)_t$", 1.4),
             ("minus $∑_j\\, (a_i \\cdot a_j)\\, c_j(t)$ for $j \\in \\{i\\} \\cup \\mathcal{N}(i)$", 1.4),
             ("divided by $\\Vert a_i \\Vert^2$, plus $c_i(t)$, then $\\max(0, \\cdot)$\n"
              "except in the last iteration and at the end of a pass,\nand 0 for $t \\geq T$", 2.0)]
    sx, sw, gap, y = fx + 0.6, fw - 1.2, 0.55, kt + 1.6
    arrow(ax, (fx + fw / 2, top + 1.7), (fx + fw / 2, y))
    for i, (step, sh) in enumerate(steps):
        if i:
            arrow(ax, (sx + sw / 2, y - gap), (sx + sw / 2, y))
        box(ax, sx, y, sw, sh, step, size=8)
        y += sh + gap
    out_y = top + 8 * pitch
    node(ax, fx, out_y, fw, h, "$c_i$, in place", "buffer", size=8)
    arrow(ax, (fx + fw / 2, kt + kh), (fx + fw / 2, out_y))
    flow_legend(ax, 1.0, top + 9 * pitch + 1.0, {"kernel": "an operation or a step of a kernel",
                                                 "buffer": "an array in memory"})
    save_svg_and_png(fig, "temporal_group_fusion")


@figure
def local_correlation_fusion():
    """masknmf's arrays of a square of the local correlation image, and the kernels of a band"""
    fig, ax = new_figure(34, 21.6)
    text(ax, 1.0, 0.6, "masknmf: a square of 81 × 81 pixels, 49 squares", size=9, ha="left", weight="bold")
    arrays = [r"$\mathbf{U}\mathbf{V}$", r"$\mathbf{A}\mathbf{C}$", r"$(\mathbf{U} q_0)\, q_1$",
              r"$e_x(t)$, from the detrender", r"$e_x(t) - \operatorname{med}(e_x)$",
              r"$|e_x(t) - \operatorname{med}(e_x)|$", r"the condition $t \in \mathcal{T}_x$: bool, 77.4 MB",
              r"1 for $t \in \mathcal{T}_x$, NaN for $t \notin \mathcal{T}_x$",
              r"$e_x(t)$ for $t \in \mathcal{T}_x$, NaN for $t \notin \mathcal{T}_x$", r"$(e_x(t) - \bar{e}_x)^2$",
              r"$\tilde{e}_x(t)\, \tilde{e}_{x+512}(t)$", r"$\tilde{e}_x(t)\, \tilde{e}_{x+1}(t)$",
              r"$\tilde{e}_x(t)\, \tilde{e}_{x+513}(t)$", r"$\tilde{e}_x(t)\, \tilde{e}_{x-511}(t)$"]
    left, width, h, pitch, top = 1.0, 11.4, 0.95, 1.25, 1.4
    for i, label in enumerate(arrays):
        node(ax, left, top + i * pitch, width, h, label, "buffer", size=8)
    vertical_bracket(ax, top + 0.05, top + (len(arrays) - 1) * pitch + h - 0.05, left + width + 0.8, "")
    text(ax, left + width + 1.4, top + (len(arrays) - 1) / 2 * pitch + h / 2,
         "about 14 arrays\nof 6,561 pixels\nby $T$ frames,\nmost of them\n310 MB", size=8, ha="left")

    fx, fw = 18.6, 14.8
    text(ax, fx, 0.6, "The kernels: a band of 16 frame rows, 32 bands", size=9, ha="left", weight="bold")
    bottom = flow(ax, fx, top, fw, [
        (r"$\mathbf{V} - q_0 q_1$: subtract_ring, once, 500.2 MB", "buffer"),
        (r"residual_traces: the first two terms of $e_x$", "kernel"),
        (r"the residual traces: 8,192 pixels by $T$ frames, 386.5 MB", "buffer"),
        (r"SplineDetrender: subtracts $\operatorname{trend}_x$ in place", "kernel"),
        (r"trace_statistics: $\operatorname{med}(e_x)$, $\operatorname{MAD}(e_x)$, $\bar{e}_x$ and $1/\zeta_x$,"
         "\nwith the trace in registers", "kernel"),
        ("4 values for each pixel", "buffer"),
        (r"neighbor_correlations: the sums of $\tilde{e}_x(t)\, \tilde{e}_{x'}(t)$ with"
         "\n4 adjacent pixels $x'$, from workgroup memory", "kernel"),
        ("4 sums for each pixel and range of frames", "buffer"),
    ], height=1.4, gap=0.8)
    flow_legend(ax, 1.0, max(bottom, top + len(arrays) * pitch) + 1.3,
                {"kernel": "a kernel", "buffer": "an array in memory"})
    save_svg_and_png(fig, "local_correlation_fusion")


# the gemm_nt examples


# the boxes of workgroup memory and of registers; the parts of A, B and C in the storage buffer are in grays
WORKGROUP_MEMORY, REGISTER = "#f6c3ad", "#bbe7d7"

# the columns of the workgroup figures: in the workgroup the steps of an invocation, and the workgroup memory with the
# registers below it, each level with the steps that use it; right of the workgroup the storage buffer. 34 units are
# the 980 pixels of the column of render.py
WORKGROUP_X, WORKGROUP_W = 0.6, 21.8
STEPS_X, STEPS_W, STEP_HEIGHT = 2.8, 10.3, 2.4
MEMORY_X, MEMORY_W = 14.1, 7.8
STORAGE_X, STORAGE_W = 23.8, 9.6
# A, B and C, 128 × 128, as squares in the storage buffer: A and B at the top, C at the bottom
MATRIX_SIZE, MATRIX_TOP = 3.5, 4.2


def save_svg_and_png(fig, name: str):
    """
    save the SVG with the text as paths, since the SVG places the glyphs of math one by one at the positions of DejaVu
    Sans, which other fonts do not fit, and a PNG next to it
    """
    with plt.rc_context({"svg.fonttype": "path"}):
        save(fig, name)
    fig.savefig(FIGURES / f"{name}.png", facecolor="white", dpi=200)


def gemm_kernel(ax, title: str, label: str, steps: list[str], tops: list[float], bottom: float):
    """the title, the workgroup with its label and the steps of an invocation at tops, and the storage buffer"""
    text(ax, WORKGROUP_X, 0.8, title, size=13.5, ha="left", weight="bold")
    box(ax, WORKGROUP_X, 1.7, WORKGROUP_W, bottom - 1.7, lw=1.4)
    text(ax, WORKGROUP_X + 0.5, 2.45, label, size=12.75, ha="left")
    for i, (y, step) in enumerate(zip(tops, steps)):
        box(ax, STEPS_X, y, STEPS_W, STEP_HEIGHT, step, size=12.75)
        if i:
            arrow(ax, (STEPS_X + STEPS_W / 2, tops[i - 1] + STEP_HEIGHT), (STEPS_X + STEPS_W / 2, y))
    node(ax, STORAGE_X, 1.7, STORAGE_W, bottom - 1.7, kind="buffer")
    text(ax, STORAGE_X + STORAGE_W / 2, 2.45, "storage buffer", size=12.75, weight="bold")


def loop_arrow(ax, first: float, last: float, offset: float, leave: float, enter: float):
    """
    the arrow out of the left of the step at top last, at the fraction leave of its height, back into the step at top
    first, at the fraction enter of its height, offset left of the steps
    """
    y0, y1 = last + leave * STEP_HEIGHT, first + enter * STEP_HEIGHT
    ax.plot([STEPS_X, STEPS_X - offset, STEPS_X - offset], [y0, y0, y1], color=BLACK, lw=1.0)
    arrow(ax, (STEPS_X - offset, y1), (STEPS_X, y1))


def loop_labels(ax, last: float, labels: list[str]):
    """the ranges of the loops that end at the step at top last, below it and the loop arrows, innermost first"""
    for i, label in enumerate(labels):
        text(ax, STEPS_X - 1.5, last + STEP_HEIGHT + 0.65 + 0.85 * i, label, size=12.75, ha="left")


def memory_box(ax, y: float, height: float, name: str, contents: str, fill: str):
    """a box of memory in the column of the memory, its name at the top and what it holds below"""
    box(ax, MEMORY_X, y, MEMORY_W, height, fill=fill)
    text(ax, MEMORY_X + MEMORY_W / 2, y + 0.7, name, size=12.75, weight="bold")
    text(ax, MEMORY_X + MEMORY_W / 2, y + 1.3, contents, size=12.75, va="top", linespacing=1.4)


def matrix_square(ax, x: float, y: float, label: str, regions: list[tuple]):
    """
    a 128 × 128 matrix as a square with its label above it, its 16 × 16 submatrices outlined, and the regions (rows,
    columns, fill) filled, rows and columns as (first, last + 1)
    """
    scale = MATRIX_SIZE / 128
    ax.add_patch(Rectangle((x, y), MATRIX_SIZE, MATRIX_SIZE, facecolor="white", edgecolor="none"))
    for (r0, r1), (c0, c1), fill in regions:
        ax.add_patch(Rectangle((x + c0 * scale, y + r0 * scale), (c1 - c0) * scale, (r1 - r0) * scale, facecolor=fill,
                               edgecolor="none"))
    for i in range(1, 8):
        ax.plot([x + 16 * i * scale] * 2, [y, y + MATRIX_SIZE], color=CIRCLE, lw=0.3)
        ax.plot([x, x + MATRIX_SIZE], [y + 16 * i * scale] * 2, color=CIRCLE, lw=0.3)
    ax.add_patch(Rectangle((x, y), MATRIX_SIZE, MATRIX_SIZE, facecolor="none", edgecolor=BLACK, lw=0.9))
    text(ax, x + MATRIX_SIZE / 2, y - 0.75, label, size=13.5)


def storage_matrices(ax, rows_a: tuple, rows_b: tuple, chunk: tuple, c_tile: tuple, bottom: float):
    """
    A and B at the top of the storage buffer and C at its bottom: the rows of A and of B of a workgroup, the chunk of
    their columns in its workgroup memory, and its tile of C, (rows, columns)
    """
    for x, label, rows in [(STORAGE_X + 0.9, r"$\mathbf{A}$", rows_a),
                           (STORAGE_X + STORAGE_W - 0.9 - MATRIX_SIZE, r"$\mathbf{B}$", rows_b)]:
        matrix_square(ax, x, MATRIX_TOP, label, [(rows, (0, 128), GRAY), (rows, chunk, DARK)])
    matrix_square(ax, STORAGE_X + (STORAGE_W - MATRIX_SIZE) / 2, bottom - 0.65 - MATRIX_SIZE,
                  r"$\mathbf{C} = \mathbf{A}\mathbf{B}^{\mathsf{T}}$", [(*c_tile, GRAY)])


@figure
def gemm_nt_naive_memory():
    """gemm_nt_naive.wgsl: the steps of an invocation, A and B from the storage buffer, for workgroup (2, 1)"""
    fig, ax = new_figure(28.6, 14.0)
    # the workgroup and its two steps, and the storage buffer with A and B level with the first step and C level with
    # the second
    wx, ww, sx, sw, sh, bx, bw = 0.6, 16.4, 2.4, 13.6, 2.4, 18.4, 9.6
    top, bottom, tops = 1.7, 13.4, [4.9, 9.0]
    text(ax, wx, 0.8, "Naive – A and B from the storage buffer", size=13.5, ha="left", weight="bold")
    box(ax, wx, top, ww, bottom - top, lw=1.4)
    text(ax, wx + 0.5, top + 0.75, r"workgroup: 16 × 16 invocations, one $c_{i,j}$ each", size=12.75, ha="left")
    box(ax, sx, tops[0], sw, sh, r"$\mathrm{sum} = \mathrm{sum} + a_{i,k}\,b_{j,k}$", size=12.75)
    box(ax, sx, tops[1], sw, sh, r"$c_{i,j} = \mathrm{sum}$", size=12.75)
    arrow(ax, (sx + sw / 2, tops[0] + sh), (sx + sw / 2, tops[1]))
    # the loop over k
    ax.plot([sx, sx - 0.8, sx - 0.8], [tops[0] + 0.75 * sh, tops[0] + 0.75 * sh, tops[0] + 0.25 * sh], color=BLACK,
            lw=1.0)
    arrow(ax, (sx - 0.8, tops[0] + 0.25 * sh), (sx, tops[0] + 0.25 * sh))
    text(ax, sx + 0.3, tops[0] + sh + 0.8, r"$k = 0, \ldots, 127$", size=12.75, ha="left")
    node(ax, bx, top, bw, bottom - top, kind="buffer")
    text(ax, bx + bw / 2, top + 0.75, "storage buffer", size=12.75, weight="bold")
    # workgroup (2, 1): rows 16 to 31 of A and of C, rows 32 to 47 of B and columns 32 to 47 of C
    matrix_square(ax, bx + 0.9, 4.2, r"$\mathbf{A}$", [((16, 32), (0, 128), GRAY)])
    matrix_square(ax, bx + bw - 0.9 - MATRIX_SIZE, 4.2, r"$\mathbf{B}$", [((32, 48), (0, 128), GRAY)])
    matrix_square(ax, bx + (bw - MATRIX_SIZE) / 2, bottom - 0.65 - MATRIX_SIZE,
                  r"$\mathbf{C} = \mathbf{A}\mathbf{B}^{\mathsf{T}}$", [((16, 32), (32, 48), GRAY)])
    arrow(ax, (bx, tops[0] + sh / 2), (sx + sw, tops[0] + sh / 2))
    arrow(ax, (sx + sw, tops[1] + sh / 2), (bx, tops[1] + sh / 2))
    save_svg_and_png(fig, "gemm_nt_naive_memory")


@figure
def gemm_nt_workgroup_memory():
    """
    gemm_nt_workgroup.wgsl: the steps of an invocation, the chunks of A and B in workgroup memory, and where they are
    in A and B for workgroup (2, 1) at k0 = 32
    """
    tops, bottom = [3.8, 7.4, 12.0], 15.3
    fig, ax = new_figure(34.0, bottom + 0.6)
    gemm_kernel(ax, "Workgroup – 16 × 16 chunk of A and B",
                r"workgroup: 16 × 16 invocations, one $c_{i,j}$ each", [
                    r"1 element of $\mathbf{A}$, 1 of $\mathbf{B}$",
                    r"$\mathrm{sum} = \mathrm{sum} + a_{i,k}\,b_{j,k}$",
                    r"$c_{i,j} = \mathrm{sum}$",
                ], tops, bottom)
    loop_arrow(ax, tops[1], tops[1], 0.8, 0.65, 0.25)
    loop_arrow(ax, tops[0], tops[1], 1.6, 0.9, 0.5)
    loop_labels(ax, tops[1], [r"$k = k_0, \ldots, k_0 + 15$", r"$k_0 = 0, 16, \ldots, 112$"])
    memory_box(ax, tops[0] + 1.2, tops[1] - tops[0] - 0.25, "workgroup memory",
               "16 × 16 chunk of $\\mathbf{A}$\n16 × 16 chunk of $\\mathbf{B}$", WORKGROUP_MEMORY)
    arrow(ax, (STORAGE_X, tops[0] + 0.6), (STEPS_X + STEPS_W, tops[0] + 0.6))
    arrow(ax, (STEPS_X + STEPS_W, tops[0] + 1.8), (MEMORY_X, tops[0] + 1.8))
    arrow(ax, (MEMORY_X, tops[1] + 0.6), (STEPS_X + STEPS_W, tops[1] + 0.6))
    arrow(ax, (STEPS_X + STEPS_W, tops[2] + STEP_HEIGHT / 2), (STORAGE_X, tops[2] + STEP_HEIGHT / 2))
    # workgroup (2, 1) at k0 = 32: rows 16 to 31 of A and of C, rows 32 to 47 of B and columns 32 to 47 of C
    storage_matrices(ax, (16, 32), (32, 48), (32, 48), ((16, 32), (32, 48)), bottom)
    save_svg_and_png(fig, "gemm_nt_workgroup_memory")


@figure
def gemm_nt_workgroup_register_memory():
    """
    gemm_nt_workgroup_register.wgsl: the steps of an invocation, the chunks of A and B in workgroup memory, 4 values of
    each and 4 × 4 sums in registers, and where they are in A, B and C for workgroup (0, 1) at k0 = 32
    """
    tops, bottom = [3.8, 7.4, 11.0, 15.6], 18.9
    fig, ax = new_figure(34.0, bottom + 0.6)
    gemm_kernel(ax, "Workgroup and registers – 64 × 16 chunk of A and B",
                r"workgroup: 16 × 16 invocations, 4 × 4 elements of $\mathbf{C}$ each", [
                    r"4 elements of $\mathbf{A}$, 4 of $\mathbf{B}$",
                    "$\\mathrm{a4} = (a_{i,k}, \\ldots, a_{i+3,k})$\n$\\mathrm{b4} = (b_{j,k}, \\ldots, b_{j+3,k})$",
                    r"$\mathrm{acc} = \mathrm{acc} + \mathrm{a4}\,\mathrm{b4}^{\mathsf{T}}$",
                    r"$c_{i,j}, \ldots, c_{i+3,j+3} = \mathrm{acc}$",
                ], tops, bottom)
    loop_arrow(ax, tops[1], tops[2], 0.8, 0.5, 0.5)
    loop_arrow(ax, tops[0], tops[2], 1.6, 0.85, 0.5)
    loop_labels(ax, tops[2], [r"$k = k_0, \ldots, k_0 + 15$", r"$k_0 = 0, 16, \ldots, 112$"])
    memory_box(ax, tops[0] + 1.2, tops[1] - tops[0] - 0.25, "workgroup memory",
               "64 × 16 chunk of $\\mathbf{A}$\n64 × 16 chunk of $\\mathbf{B}$", WORKGROUP_MEMORY)
    memory_box(ax, tops[1] + 1.35, tops[3] - tops[1] - 0.15, "registers",
               "a4: 4 values\nb4: 4 values\nacc: 4 × 4 sums", REGISTER)
    arrow(ax, (STORAGE_X, tops[0] + 0.6), (STEPS_X + STEPS_W, tops[0] + 0.6))
    arrow(ax, (STEPS_X + STEPS_W, tops[0] + 1.8), (MEMORY_X, tops[0] + 1.8))
    arrow(ax, (MEMORY_X, tops[1] + 0.6), (STEPS_X + STEPS_W, tops[1] + 0.6))
    arrow(ax, (STEPS_X + STEPS_W, tops[1] + 1.8), (MEMORY_X, tops[1] + 1.8))
    arrow(ax, (MEMORY_X, tops[2] + 0.6), (STEPS_X + STEPS_W, tops[2] + 0.6))
    arrow(ax, (STEPS_X + STEPS_W, tops[2] + 1.8), (MEMORY_X, tops[2] + 1.8))
    arrow(ax, (MEMORY_X, tops[3] + 0.6), (STEPS_X + STEPS_W, tops[3] + 0.6))
    arrow(ax, (STEPS_X + STEPS_W, tops[3] + 1.8), (STORAGE_X, tops[3] + 1.8))
    # workgroup (0, 1) at k0 = 32: rows 64 to 127 of A and of C, rows 0 to 63 of B and columns 0 to 63 of C
    storage_matrices(ax, (64, 128), (0, 64), (32, 48), ((64, 128), (0, 64)), bottom)
    save_svg_and_png(fig, "gemm_nt_workgroup_register_memory")


# the concept of kernel fusion


def double_arrow(ax, start: tuple, end: tuple):
    """an arrow with a head at each end"""
    ax.annotate("", xy=end, xytext=start, arrowprops={"arrowstyle": "<|" + ARROW, "color": BLACK, "lw": 1.0,
                                                      "shrinkA": 0, "shrinkB": 0})


@figure
def fusion_concept():
    """
    the steps of an eager implementation, each reading and writing the storage buffer, and the same steps fused into
    one kernel, reading and writing workgroup memory or registers and writing only the result to the storage buffer
    """
    fig, ax = new_figure(33.2, 15.5)
    top, bottom, sw, sh, bw = 1.7, 14.9, 5.0, 2.4, 3.4
    # step 1, step 2, the dots, step n
    tops, dots = [3.4, 6.8, 11.6], 10.4
    labels = ["step 1", "step 2", "step $n$"]

    # the eager implementation: every step reads and writes the storage buffer
    ex, ebx = 0.6, 7.2
    text(ax, ex, 0.8, "Naive eager implementation", size=13.5, ha="left", weight="bold")
    for y, label in zip(tops, labels):
        node(ax, ex, y, sw, sh, label, "kernel", size=12.75)
        double_arrow(ax, (ex + sw, y + sh / 2), (ebx, y + sh / 2))
    text(ax, ex + sw / 2, dots, "⋮", size=16)
    node(ax, ebx, top, bw, bottom - top, kind="buffer")
    text(ax, ebx + bw / 2, top + 0.35, "storage\nbuffer", size=12.75, weight="bold", va="top")

    # the fused kernel: the steps read and write workgroup memory or registers, the storage buffer only at the start
    # and the end
    kx, kw, fx, mx, mw, fbx = 12.4, 15.4, 13.0, 19.4, 7.8, 29.2
    text(ax, kx, 0.8, "Fused kernel", size=13.5, ha="left", weight="bold")
    box(ax, kx, top, kw, bottom - top, lw=1.4)
    text(ax, kx + 0.5, top + 0.75, "workgroup", size=12.75, ha="left")
    for y, label in zip(tops, labels):
        box(ax, fx, y, sw, sh, label, size=12.75)
    arrow(ax, (fx + sw / 2, tops[0] + sh), (fx + sw / 2, tops[1]))
    arrow(ax, (fx + sw / 2, tops[1] + sh), (fx + sw / 2, dots - 0.55))
    text(ax, fx + sw / 2, dots, "⋮", size=16)
    arrow(ax, (fx + sw / 2, dots + 0.55), (fx + sw / 2, tops[2]))
    m0, m1 = tops[0] + 1.2, tops[2] + 1.2
    box(ax, mx, m0, mw, m1 - m0, "workgroup memory /\nregisters", fill=LIGHT, size=12.75, weight="bold")
    double_arrow(ax, (fx + sw, tops[0] + 1.8), (mx, tops[0] + 1.8))
    double_arrow(ax, (fx + sw, tops[1] + sh / 2), (mx, tops[1] + sh / 2))
    double_arrow(ax, (fx + sw, tops[2] + 0.6), (mx, tops[2] + 0.6))
    node(ax, fbx, top, bw, bottom - top, kind="buffer")
    text(ax, fbx + bw / 2, top + 0.35, "storage\nbuffer", size=12.75, weight="bold", va="top")
    arrow(ax, (fbx, tops[0] + 0.6), (fx + sw, tops[0] + 0.6))
    arrow(ax, (fx + sw, tops[2] + 1.8), (fbx, tops[2] + 1.8))
    save_svg_and_png(fig, "fusion_concept")


@figure
def block_sketch_simple():
    """
    the sketch XΩ of a block computed by three kernels, each reading and writing the storage buffer, and by
    block_sketch, which keeps the values of a pixel in registers and writes only its row of XΩ
    """
    fig, ax = new_figure(33.9, 18.9)
    top, bottom, sh, bw = 1.7, 18.3, 2.0, 3.4

    # eager: every kernel reads its input from the storage buffer and writes its result to it
    ex, esw, ebx = 0.6, 6.6, 8.6
    text(ax, ex, 0.8, "Eager implementation", size=13.5, ha="left", weight="bold")
    for y, label in zip([3.3, 9.4, 15.5], [r"load $\mathbf{Y}$", r"$\mathbf{X} = (\mathbf{Y} - \mu)/\sigma$",
                                           r"$\mathbf{X}\mathbf{\Omega}$"]):
        node(ax, ex, y, esw, sh, label, "kernel", size=12.75)
        double_arrow(ax, (ex + esw, y + sh / 2), (ebx, y + sh / 2))
    node(ax, ebx, top, bw, bottom - top, kind="buffer")
    text(ax, ebx + bw / 2, top + 0.35, "storage\nbuffer", size=12.75, weight="bold", va="top")

    # block_sketch: the values of the pixel stay in registers, its row of XΩ is written once
    kx, kw, fx, fsw, mx, mw, fbx = 13.0, 15.7, 14.2, 9.0, 24.4, 3.8, 29.9
    tops = [3.3, 6.2, 9.1, 12.0, 15.5]
    text(ax, kx, 0.8, "Fused kernel: block_sketch", size=13.5, ha="left", weight="bold")
    box(ax, kx, top, kw, bottom - top, lw=1.4)
    text(ax, kx + 0.5, top + 0.75, r"invocation: pixel $x$", size=12.75, ha="left")
    for i, (y, label) in enumerate(zip(tops, ["load next 16 frames", "unpack 16 int16 values",
                                              r"$X_{x,t} = (Y_{x,t} - \mu_x)/\sigma_x$",
                                              r"$\mathrm{sum} = \mathrm{sum} + X_{x,t}\,\mathbf{\Omega}_t$",
                                              r"$(\mathbf{X}\mathbf{\Omega})_x = \mathrm{sum}$"])):
        box(ax, fx, y, fsw, sh, label, size=12.75)
        if i:
            arrow(ax, (fx + fsw / 2, tops[i - 1] + sh), (fx + fsw / 2, y))
    # the loop over the steps of 16 frames
    ax.plot([fx, fx - 0.8, fx - 0.8], [tops[3] + 0.75 * sh, tops[3] + 0.75 * sh, tops[0] + 0.25 * sh], color=BLACK,
            lw=1.0)
    arrow(ax, (fx - 0.8, tops[0] + 0.25 * sh), (fx, tops[0] + 0.25 * sh))
    text(ax, fx - 0.6, tops[3] + sh + 0.75, r"$\lceil T/16 \rceil$ times", size=12.75, ha="left")
    box(ax, mx, tops[0] + 1.0, mw, tops[4] - tops[0], "registers", fill=LIGHT, size=12.75, weight="bold")
    double_arrow(ax, (fx + fsw, tops[0] + 1.5), (mx, tops[0] + 1.5))
    for y in tops[1:4]:
        double_arrow(ax, (fx + fsw, y + sh / 2), (mx, y + sh / 2))
    double_arrow(ax, (fx + fsw, tops[4] + 0.5), (mx, tops[4] + 0.5))
    node(ax, fbx, top, bw, bottom - top, kind="buffer")
    text(ax, fbx + bw / 2, top + 0.35, "storage\nbuffer", size=12.75, weight="bold", va="top")
    arrow(ax, (fbx, tops[0] + 0.5), (fx + fsw, tops[0] + 0.5))
    arrow(ax, (fx + fsw, tops[4] + 1.5), (fbx, tops[4] + 1.5))
    save_svg_and_png(fig, "block_sketch_simple")


@figure
def masknmf_pipeline_simple():
    """
    masknmf from the motion corrected movie: the compression UV of its blocks with patchwise SVDs, and the demixing of
    UV with NMF into the spatial components A and the temporal components C
    """
    fig, ax = new_figure(33.8, 6.0)
    top, h, gap = 0.6, 2.8, 1.1
    # (width, "array" or "operation", lines inside, caption below)
    boxes = [
        (4.6, "array", [r"$\mathbf{Y}$", r"$p \times T$"], "motion corrected\nmovie"),
        (7.4, "operation", ["compression", "patchwise SVD", r"blocks $\mathbf{X}$, sketches $\mathbf{X}\mathbf{\Omega}$"],
         None),
        (4.2, "array", [r"$\mathbf{U}$: $p \times r$", r"$\mathbf{V}$: $r \times T$"], "compressed\nmovie"),
        (6.6, "operation", ["demixing", "NMF", r"$\mathbf{U}\mathbf{V} \approx \mathbf{A}\mathbf{C} + \mathbf{U} q_0 q_1$"],
         None),
        (4.8, "array", [r"$\mathbf{A}$: $p \times k$", r"$\mathbf{C}$: $k \times T$"], "spatial and\ntemporal components"),
    ]
    x = 0.8
    for i, (w, kind, lines, caption) in enumerate(boxes):
        # the arrays light blue, the operations light purple with the thicker outline of the kernels of the other figures
        box(ax, x, top, w, h, fill="#cde2fb" if kind == "array" else "#ddd0f3", lw=1.0 if kind == "array" else 1.4)
        for j, line in enumerate(lines):
            y = top + h / 2 + (j - (len(lines) - 1) / 2) * 0.8
            text(ax, x + w / 2, y, line, size=12.75, weight="bold" if kind == "operation" and j == 0 else "normal")
        if caption is not None:
            text(ax, x + w / 2, top + h + 0.45, caption, size=12.75, va="top", linespacing=1.3)
        if i:
            arrow(ax, (x - gap, top + h / 2), (x, top + h / 2))
        x += w + gap
    save_svg_and_png(fig, "masknmf_pipeline_simple")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--png", type=Path, help="also write PNG previews into this directory")
    png_dir = parser.parse_args().png
    if png_dir is not None:
        png_dir.mkdir(parents=True, exist_ok=True)

    for draw in FIGURE_FUNCTIONS:
        draw()
