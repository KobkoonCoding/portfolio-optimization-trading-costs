"""The look of the white charts. Ask `plate` for a sheet, draw into the box it returns, call `save`.
Sizes are in pixels of a sheet 1600 wide. A phone shows the sheet about 360 pixels wide, so 54 here is 12 there.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

PAPER, INK = "#FFFFFF", "#111111"
OURS, CONTRAST = "#0B4F9E", "#C8440A"
OURS_TINT, CONTRAST_TINT = "#D6E3F3", "#FBE3D8"
WIDTH, HEIGHT, DPI = 1600, 1200, 100
MARGIN = 64
TITLE, LABEL, SMALLEST = 100, 60, 54
MAX_TITLE = 28
FONT = "OpenSans"


def _family() -> str:
    folder = next(f for f in (Path(__file__).parent / "fonts", Path(__file__).parents[1] / "fonts") if f.is_dir())
    for weight in ("Medium", "Bold"):
        font_manager.fontManager.addfont(str(folder / f"{FONT}-{weight}.ttf"))
    return f"{FONT} Plate"


FAMILY = _family()


def points(pixels: float) -> float:
    return pixels * 72 / DPI


def write(fig: plt.Figure, x: float, y: float, text: str, *, size: float = LABEL, color: str = INK, bold: bool = False, **kw) -> None:
    """Text on the sheet, position in pixels from the top left. Refuses text that a phone cannot show, and pale text."""
    if size < SMALLEST:
        raise ValueError(f"{size} px is under {SMALLEST}: put this text in the README instead")
    if color not in (INK, OURS, CONTRAST, PAPER):
        raise ValueError("text is ink, OURS or CONTRAST")
    if color == CONTRAST and not bold:
        raise ValueError("CONTRAST has 4.9:1 on white, enough only for large bold text")
    fig.text(x / WIDTH, 1 - y / HEIGHT, text, fontsize=points(size), family=FAMILY, weight=700 if bold else 500, color=color,
             va=kw.pop("va", "top"), linespacing=1.15, **kw)


def plate(title: str) -> plt.Figure:
    if len(title) > MAX_TITLE:
        raise ValueError(f"title at most {MAX_TITLE} characters, this has {len(title)}")
    fig = plt.figure(figsize=(WIDTH / DPI, HEIGHT / DPI), dpi=DPI, facecolor=PAPER)
    write(fig, MARGIN, 48, title, size=TITLE, bold=True)
    return fig


def box(fig: plt.Figure, x: float, y: float, w: float, h: float) -> plt.Axes:
    """Bare axes, position in pixels from the top left."""
    ax = fig.add_axes((x / WIDTH, 1 - (y + h) / HEIGHT, w / WIDTH, h / HEIGHT), facecolor="none")
    ax.set_axis_off()
    return ax


def save(fig: plt.Figure, out: str | Path) -> Path:
    path = Path(out)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, facecolor=PAPER)
    plt.close(fig)
    return path
