"""The card: task, result, equations and code of the project on one dark sheet.

Usage: python docs/draw/card.py   (reads card.html and results/, writes docs/images/card.png)

Needs pandoc for the equations and Chrome or Chromium for the picture; without them it says so and changes nothing.
Set BROWSER to the program if it is not found. It stops when words run over the margin or the card gets too long.
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageChops

import dark as look
from page_numbers import MONTHS, ROOT, main as page_numbers, paths
from plate import points

sys.path.insert(0, str(ROOT / "scripts"))
from write_docs import fill, flatten  # noqa: E402

HERE = Path(__file__).resolve().parent
TARGET = HERE.parent / "images" / "card.png"
WIDTH, MARGIN, LONGEST, SMALLEST = 1200, 56, 2700, 38
CEILING = 4.9
PANELS = {"usual": (look.WRONG, look.LOST, 9), "usual_aware": (look.OURS, "#1C3047", 5), "ours": (look.OURS, "#1C3047", 11)}
BROWSERS = ("google-chrome", "chromium", "chromium-browser", "chrome", "C:/Program Files/Google/Chrome/Application/chrome.exe",
            "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")


def panels(folder: Path) -> dict[str, str]:
    """The same dollar three times, on one scale."""
    out, known, x = {}, paths(), np.arange(MONTHS + 1)
    for name, (color, area, width) in PANELS.items():
        sheet = look.Sheet(320, width=640)
        ax = sheet.axes(14, 14, 612, 296)
        ax.set_xlim(0, MONTHS)
        ax.set_ylim(0, CEILING)
        y = np.concatenate([[1.0], known[name].to_numpy()])
        ax.fill_between(x, 0, y, color=area, lw=0)
        ax.plot(x, y, color=color, lw=points(width), solid_capstyle="round", solid_joinstyle="round", clip_on=False)
        target = folder / f"{name}.png"
        sheet.fig.savefig(target, facecolor=look.GROUND)
        look.plt.close(sheet.fig)
        out[name] = target.as_uri()
    return out


def mathml(found: re.Match) -> str:
    done = subprocess.run(["pandoc", "-f", "latex", "-t", "html", "--mathml"], input=f"${found[1]}$", capture_output=True, text=True, encoding="utf-8", check=True)
    math = re.search(r"<math.*?</math>", done.stdout, re.S)
    if not math or done.stderr:
        raise SystemExit(f"pandoc cannot read {found[1]}: {done.stderr}")
    return re.sub(r"<annotation.*?</annotation>", "", math[0], flags=re.S)


def page(known: dict, folder: Path) -> str:
    style = (HERE / "card.css").read_text(encoding="utf-8").replace('url("fonts/', f'url("{(HERE / "fonts").as_uri()}/')
    text = fill((HERE / "card.html").read_text(encoding="utf-8"), flatten(known, "page")).replace('<link rel="stylesheet" href="card.css">', f"<style>{style}</style>")
    small = [s for s in re.findall(r"font(?:-size)?:[^;}]*?(\d+)px", text) if int(s) < SMALLEST]
    if small:
        raise SystemExit(f"letters of {small} px cannot be read on a phone, at least {SMALLEST}")
    for name, uri in panels(folder).items():
        text = text.replace(f"[{name}]", uri)
    return re.sub(r"<tex>(.*?)</tex>", mathml, text, flags=re.S)


def photograph(browser: str, text: str, folder: Path) -> Image.Image:
    source, shot = folder / "card.html", folder / "card.png"
    source.write_text(text, encoding="utf-8")
    subprocess.run([browser, "--headless=new", "--disable-gpu", "--hide-scrollbars", "--allow-file-access-from-files", f"--user-data-dir={folder / 'profile'}",
                    f"--window-size={WIDTH},{LONGEST + 600}", "--virtual-time-budget=4000", f"--screenshot={shot}", source.as_uri()], capture_output=True, check=True, timeout=90)
    with Image.open(shot) as im:
        return im.convert("RGB")


def card(known: dict) -> None:
    browser = os.environ.get("BROWSER") or next((b for b in BROWSERS if shutil.which(b)), None)
    if not browser or not shutil.which("pandoc"):
        print("card.png stays as it is: pandoc or Chrome is missing")
        return
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as name:
        sheet = photograph(browser, page(known, Path(name)), Path(name))
    left, _, right, bottom = ImageChops.difference(sheet, Image.new("RGB", sheet.size, sheet.getpixel((2, 2)))).getbbox()
    sheet = sheet.crop((0, 0, WIDTH, min(bottom + 44, sheet.height)))
    if right > WIDTH - MARGIN + 6 or left < MARGIN - 8:
        raise SystemExit(f"words run over the margin: ink from {left} to {right}, allowed {MARGIN} to {WIDTH - MARGIN}")
    if sheet.height > LONGEST:
        raise SystemExit(f"too long: {sheet.height}, at most {LONGEST}")
    sheet.save(TARGET, optimize=True)


if __name__ == "__main__":
    card(page_numbers())
