"""Turn examples/plan_a_portfolio.py into a notebook, run it and keep its output, so that it can be read without running.

Usage: python docs/draw/notebook.py   (needs: pip install -e .[notebook])
"""
from __future__ import annotations

import re
from pathlib import Path

import nbformat
from nbclient import NotebookClient

FOLDER = Path(__file__).parents[2] / "examples"


def cells(script: str) -> list:
    """The script has numbered comments. Each becomes a text cell, the code after it a code cell."""
    intro, body = script.split('"""')[1], script.split('"""', 2)[2]
    head, *steps = re.split(r"^# (?=\d+\. )", body, flags=re.M)
    out = [nbformat.v4.new_markdown_cell(f"# Choose a portfolio that plans for trading costs\n\n{intro}"), nbformat.v4.new_code_cell(head.strip())]
    for step in steps:
        rows = step.splitlines()
        n = next(i for i, row in enumerate(rows) if i and not row.startswith("#"))
        text = " ".join(row.removeprefix("#").strip() for row in rows[:n])
        code = "\n".join(rows[n:]).split("picture = Path(__file__)")[0].strip()
        out += [nbformat.v4.new_markdown_cell(text), nbformat.v4.new_code_cell(code)]
    return out


def main() -> None:
    book = nbformat.v4.new_notebook(cells=cells((FOLDER / "plan_a_portfolio.py").read_text(encoding="utf-8")))
    book.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    for number, cell in enumerate(book.cells):
        cell["id"] = f"cell-{number}"
    NotebookClient(book, timeout=600, resources={"metadata": {"path": str(FOLDER)}}).execute()
    for cell in book.cells:
        cell.metadata.pop("execution", None)
    nbformat.write(book, FOLDER / "plan_a_portfolio.ipynb")
    print("wrote examples/plan_a_portfolio.ipynb")


if __name__ == "__main__":
    main()
