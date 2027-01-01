"""One dollar from 2006 to 2025: the main picture, which plays once and stays, a still of it, and the picture for link previews."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

import dark as look
from page_numbers import MONTHS, paths, slide
from plate import points

IMAGES = Path(__file__).resolve().parents[1] / "images"
CEILING = 13.0
GIF_WIDTH = 1200
X = np.arange(MONTHS + 1)
WHOLE = (1.0, 1.0, 1.0, 1.0)


def path_from_one(series) -> np.ndarray:
    return np.concatenate([[1.0], series.to_numpy()])


def line(ax, y: np.ndarray, color: str, width: float, fade: float = 1.0) -> None:
    ax.plot(X[: len(y)], y, color=color, lw=points(width), alpha=fade, solid_capstyle="round", solid_joinstyle="round", clip_on=False)


def moment(ends: dict, p: dict, lead: str, state: tuple[float, float, float, float] = WHOLE, height: int = 1060):
    """The paper profit has grown to `grown`, a share `charged` of the costs is taken, the planners have grown to `planned`."""
    grown, charged, planned, fade = state
    s = look.Sheet(height)
    left, top, wide, high = look.MARGIN, 200, 740, height - 420
    ax = s.axes(left, top, wide, high)
    ax.set_xlim(0, MONTHS)
    ax.set_ylim(0, CEILING)

    def at(dollars: float) -> float:
        return top + high * (1 - dollars / CEILING)

    def label(amount: float, words: str, color: str, place: float) -> None:
        s.write(left + wide + 30, place + 21, f"${amount:.2f}", color, 60, bold=True, alpha=fade)
        s.write(left + wide + 268, place + 21, words, color, alpha=fade)

    s.write(left, 128, "Trade only what pays", size=100, bold=True)
    paper = path_from_one(p["paper"])[: max(2, round(grown * MONTHS) + 1)]
    if charged > 0:
        now = slide(np.array([charged]))[0]
        ax.fill_between(X, now, paper, color=look.LOST, lw=0, alpha=fade)
    line(ax, paper, look.INK, 9, fade)
    label(paper[-1], "on paper", look.INK, at(paper[-1]))
    if charged > 0:
        line(ax, now, look.WRONG, 9, fade)
        if at(now[-1]) - at(paper[-1]) > 75:
            label(now[-1], "after costs", look.WRONG, max(at(now[-1]), at(ends["usual_aware"]) + 78) if planned > 0 else at(now[-1]))
        s.write(left, 345, "Shaded: lost to costs", look.WRONG, bold=True, alpha=fade)
    if planned > 0:
        stop = max(2, round(planned * MONTHS) + 1)
        for key, words, width, up in (("usual_aware", "standard method", 4, 0), ("ours", "this work", 12, min(0, at(ends["usual_aware"]) - 72 - at(ends["ours"])))):
            y = path_from_one(p[key])[:stop]
            line(ax, y, look.OURS, width, fade)
            label(y[-1], words, look.OURS, at(ends[key]) + up)
        s.write(left, 260, "Blue: plans for costs", look.OURS, bold=True, alpha=fade)
    s.write(left, height - 125, "$1 tested on past data, 2006 to 2025")
    s.write(left, height - 50, lead, bold=True)
    return s.fig


def smooth(t: float) -> float:
    return float(np.clip(t, 0, 1) ** 2 * (3 - 2 * np.clip(t, 0, 1)))


def story() -> list[tuple[tuple[float, float, float, float], int]]:
    """(grown, charged, planned, fade) and milliseconds of every frame. It begins and ends with the whole result."""
    gone = [((1.0, 1.0, 1.0, 1 - k / 6), 60) for k in range(1, 6)]
    rise = [((smooth(k / 40), 0.0, 0.0, min(1.0, k / 6)), 60) for k in range(1, 41)]
    fall = [((1.0, smooth(k / 40), 0.0, 1.0), 60) for k in range(1, 41)]
    plan = [((1.0, 1.0, smooth(k / 34), 1.0), 60) for k in range(1, 34)]
    return [(WHOLE, 2000), *gone, *rise, ((1.0, 0.0, 0.0, 1.0), 800), *fall, ((1.0, 1.0, 0.0, 1.0), 800), *plan, (WHOLE, 1000)]


def pixels(fig) -> Image.Image:
    fig.canvas.draw()
    out = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy())
    look.plt.close(fig)
    return out


def main_picture(n: dict) -> None:
    p, moments = paths(), story()
    gap, low, high = (f"{n['lead_over_usual_aware'][k]:.1f}".replace("-", "\u2212") for k in ("gap", "low", "high"))
    lead = f"Lead {gap} points a year, 95% range {low} to {high}"
    whole = pixels(moment(n["dollars"], p, lead))
    size = (GIF_WIDTH, round(whole.height * GIF_WIDTH / whole.width))
    frames = [pixels(moment(n["dollars"], p, lead, state)).resize(size, Image.Resampling.LANCZOS) for state, _ in moments]
    seen = np.vstack([np.asarray(frames[k]) for k in (0, 2, 4)])
    palette = Image.fromarray(seen).quantize(128, dither=Image.Dither.NONE)
    small = [f.quantize(palette=palette, dither=Image.Dither.NONE) for f in frames]
    small[0].save(IMAGES / "main.gif", save_all=True, append_images=small[1:], duration=[wait for _, wait in moments], optimize=True)  # no `loop`: it plays once
    whole.save(IMAGES / "main.png", optimize=True)
    pixels(moment(n["dollars"], p, lead, height=800)).resize((1280, 640), Image.Resampling.LANCZOS).save(IMAGES / "social.png", optimize=True)
