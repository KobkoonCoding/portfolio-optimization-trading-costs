"""The four-rules picture and the three result charts of the front page. Numbers come from page_numbers.py, the look from plate.py."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

import plate as look
from page_numbers import OURS, RESULTS

IMAGES = Path(__file__).resolve().parents[1] / "images"
RIGHT = look.WIDTH - look.MARGIN


def sheet(title: str):
    """A plate, and axes over all of it whose units are the pixels of the sheet, counted from the top left."""
    fig = look.plate(title)
    ax = look.box(fig, 0, 0, look.WIDTH, look.HEIGHT)
    ax.set_xlim(0, look.WIDTH)
    ax.set_ylim(look.HEIGHT, 0)
    return fig, ax


def small(fig, x: float, y: float, text: str, color: str = look.INK, bold: bool = False, **kw) -> None:
    look.write(fig, x, y, text, size=look.SMALLEST, color=color, bold=bold, **kw)


def bar(ax, x: float, y: float, width: float, height: float, color: str) -> None:
    ax.add_patch(look.plt.Rectangle((x, y), width, height, color=color, lw=0))


def span(ax, xs: tuple[float, float], ys: tuple[float, float]) -> None:
    """A 95% range: an ink line beside the bar it belongs to."""
    ax.plot(xs, ys, color=look.INK, lw=look.points(6), solid_capstyle="butt")


def signed(value: float, digits: int = 1) -> str:
    text = f"{value:.{digits}f}"
    return text.removeprefix("-") if float(text) == 0 else text.replace("-", "\u2212")


def arrow(ax, x: float, y: float, length: float, color: str) -> None:
    ax.arrow(x, y, length, 0, width=22, head_width=64, head_length=46, length_includes_head=True, color=color, lw=0)


def how(n: dict) -> None:
    fig, ax = sheet("The four rules")
    left, right, upper, lower = look.MARGIN, 856, 210, 720
    for x, y, title in ((left, upper, "1  Wait until published"), (right, upper, "2  Cancel opposite orders"),
                        (left, lower, "3  Skip costly trades"), (right, lower, "4  Separate the test years")):
        small(fig, x, y, title, bold=True)

    signals = pd.read_csv(RESULTS / "positions_me20.csv").groupby("year").size()
    floor, step = upper + 370, 660 / len(signals)
    for k, count in enumerate(signals):
        tall = 200 * count / signals.max()
        bar(ax, left + k * step, floor - tall, step * 0.6, tall, look.OURS)
    small(fig, left, floor - 145, f"{signals.iloc[0]}", va="bottom", bold=True)
    small(fig, left + 660, floor - 208, f"up to {signals.max()} signals", va="bottom", ha="right", bold=True)
    small(fig, left, floor + 4, "2006")
    small(fig, left + 660, floor + 4, "2025", ha="right")

    for row, words, start, length, color in ((0, "buy 100", 1120, 400, look.INK), (1, "sell 80", 1440, -320, look.INK), (2, "buy 20", 1120, 80, look.OURS)):
        y = upper + 145 + 110 * row
        arrow(ax, start, y, length, color)
        small(fig, right, y, words, color, bold=color == look.OURS, va="center")

    for row, gain, cost, verdict in ((0, 330, 130, "trade"), (1, 110, 220, "skip")):
        y = lower + 100 + 165 * row
        for shift, length, color, words in ((0, gain, look.OURS, "gain"), (66, cost, look.CONTRAST, "cost")):
            bar(ax, left + 150, y + 12 + shift, length, 44, color)
            small(fig, left, y + 34 + shift, words, color, bold=True, va="center")
        small(fig, left + 660, y + 67, verdict, bold=True, va="center", ha="right")

    y, middle = lower + 140, right + 336
    bar(ax, right, y, 326, 130, look.OURS_TINT)
    bar(ax, middle + 10, y, 334, 130, look.OURS)
    small(fig, right + 163, y + 65, "build", va="center", ha="center", bold=True)
    small(fig, middle + 177, y + 65, "test", look.PAPER, va="center", ha="center", bold=True)
    ax.plot([middle, middle], [y - 30, y + 160], color=look.INK, lw=look.points(8))
    small(fig, right, y + 150, "to 2005")
    small(fig, middle + 18, y + 150, "2006 to 2025")
    look.save(fig, IMAGES / "how.png")


def result_costs(n: dict) -> None:
    rows = (("This work", "priced", OURS), ("Standard method", "KNS", "KNS, cost-aware"), ("Random features", "Fourier ridge", "Fourier ridge, cost-aware"),
            ("Decision trees", "trees", "trees, cost-aware"), ("Equal split", "equal", None))
    fig, ax = sheet("Planning helped all four")
    zero, unit, thick = 800, 43, 38
    small(fig, look.MARGIN, 190, "Orange: ignores costs", look.CONTRAST, bold=True)
    small(fig, 800, 190, "Blue: plans for costs", look.OURS, bold=True)
    y = 290
    for name, blind, aware in rows:
        ours = name == "This work"
        keys = [(blind, look.CONTRAST)] + ([(aware, look.OURS)] if aware else [])
        small(fig, look.MARGIN, y + 33 * len(keys) - 6, name, look.OURS if ours else look.INK, bold=ours, va="center")
        for key, color in keys:
            g = n["gain"][key]
            bar(ax, zero + min(0, g["net"]) * unit, y, abs(g["net"]) * unit, thick, color)
            span(ax, (zero + g["low"] * unit, zero + g["high"] * unit), (y + thick + 9,) * 2)
            small(fig, RIGHT, y + 24, f"{signed(g['net'])}%", color, bold=True, va="center", ha="right")
            y += 64
        y += 26
    ax.plot([zero, zero], [280, y - 26], color=look.INK, lw=look.points(5))
    market = zero + n["market"] * unit
    ax.plot([market, market], [280, y - 20], color=look.INK, lw=look.points(5), ls=(0, (2.5, 2)), zorder=0)
    small(fig, market, y - 22, f"US stock market {n['market']:.1f}%", ha="center")
    small(fig, look.MARGIN, 1100, "Gain a year, all pay costs. Lines: 95% range")
    look.save(fig, IMAGES / "result_costs.png")


def result_realistic(n: dict) -> None:
    names = {"no costs": "pay for trading", "original construction with small stocks": "skip tiniest stocks", "tuning afterwards": "no hindsight",
             "unpublished predictors": "wait until published"}
    fig, ax = sheet(f"{n['usual_test']:.0f}% a year shrinks to {n['realistic_test']:.0f}%")
    zero, unit, thick, step = 650, 24, 84, 140
    level, y = n["usual_test"], 230

    def row(words: str, start: float, length: float, amount: str, color: str, bold: bool) -> None:
        bar(ax, zero + start * unit, y, length * unit, thick, color)
        small(fig, look.MARGIN, y + thick / 2, words, bold=bold, va="center")
        small(fig, zero + (start + length) * unit + 20, y + thick / 2, amount, color, bold=True, va="center")

    row("Usual test", 0, level, f"{level:.1f}%", look.INK, True)
    for key, value in sorted(n["parts"].items(), key=lambda kv: -kv[1]):
        y += step
        row(names[key], level - value, value, f"\u2212{value:.1f}", look.CONTRAST, False)
        level -= value
    y += step
    row("Realistic test", 0, level, f"{level:.1f}%", look.INK, True)
    small(fig, look.MARGIN, 1085, "The standard method, 2006 to 2025")
    look.save(fig, IMAGES / "result_realistic.png")


def result_fading(n: dict) -> None:
    groups = (("Published by 2005", "before", "published by 2005: before publication", "published by 2005: 2006 on"),
              ("Not yet published", "to 2005", "published 2008 or later: to 2005", "published 2008 or later: 2006 to publication"))
    fig, ax = sheet("Unpublished signals fade too")
    floor, unit, wide = 940, 1000, 230
    for left, (title, early, before, after) in zip((look.MARGIN, 856), groups):
        small(fig, left, 200, title, bold=True)
        for x, key, words, color in ((left, before, early, look.INK), (left + 370, after, "from 2006", look.CONTRAST)):
            v = n["month"][key]
            bar(ax, x, floor - v["bp"] * unit, wide, v["bp"] * unit, color)
            span(ax, (x + wide + 28,) * 2, (floor - v["low"] * unit, floor - v["high"] * unit))
            look.write(fig, x, floor - v["bp"] * unit - 10, f"{v['bp']:.2f}%", bold=True, color=color, va="bottom")
            small(fig, x, floor + 14, words)
    ax.plot([look.MARGIN, RIGHT], [floor, floor], color=look.INK, lw=look.points(5))
    small(fig, look.MARGIN, 1085, "Average gain of one signal in a month")
    look.save(fig, IMAGES / "result_fading.png")


CHARTS = (how, result_costs, result_realistic, result_fading)
