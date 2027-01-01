"""The dark look of the main picture and the card. Sizes are in pixels of a sheet 1600 wide, counted from the top left.

Near black and not black, because pure black against white glares. On this ground the words have a contrast of 18 : 1,
blue 7.8 : 1 and orange 7.6 : 1. Blue is what plans for costs, orange what is lost, white is everything else.
"""
from __future__ import annotations

import matplotlib.pyplot as plt

from plate import DPI, FAMILY, points

GROUND, INK, OURS, WRONG = "#0B0C0E", "#F4F6F8", "#5AA7FF", "#FF7A45"
LOST = "#40221A"  # the area between two lines, never a word
WIDTH, MARGIN, SMALLEST = 1600, 64, 54


class Sheet:
    def __init__(self, height: int, width: int = WIDTH) -> None:
        self.width, self.height = width, height
        self.fig = plt.figure(figsize=(width / DPI, height / DPI), dpi=DPI, facecolor=GROUND)

    def axes(self, x: float, y: float, w: float, h: float) -> plt.Axes:
        ax = self.fig.add_axes((x / self.width, 1 - (y + h) / self.height, w / self.width, h / self.height), facecolor="none")
        ax.set_axis_off()
        return ax

    def write(self, x: float, y: float, text: str, color: str = INK, size: float = SMALLEST, bold: bool = False, **kw) -> None:
        if size < SMALLEST:
            raise ValueError(f"{size} pixels cannot be read on a phone, at least {SMALLEST}")
        self.fig.text(x / self.width, 1 - y / self.height, text, fontsize=points(size), family=FAMILY, weight=700 if bold else 500, color=color, **({"va": "baseline"} | kw))
