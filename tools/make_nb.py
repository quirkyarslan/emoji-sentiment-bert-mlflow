"""Convert a `# %%`-style .py source into a Jupyter notebook.

Usage: python3 tools/make_nb.py SRC.py OUT.ipynb

Cells start with `# %%` (code) or `# %% [markdown]` (markdown; lines
are un-commented by stripping a leading "# ").
"""

import json
import sys


def parse(src):
    cells, kind, buf = [], None, []

    def flush():
        if kind is None:
            return
        text = "\n".join(buf).strip("\n")
        if kind == "markdown":
            text = "\n".join(l[2:] if l.startswith("# ") else l.lstrip("#") for l in text.splitlines())
        if text:
            cells.append((kind, text))

    for line in src.splitlines():
        if line.startswith("# %%"):
            flush()
            kind, buf = ("markdown" if "[markdown]" in line else "code"), []
        elif kind is not None:
            buf.append(line)
    flush()
    return cells


def to_nb(cells):
    out = []
    for kind, text in cells:
        lines = text.splitlines(keepends=True)
        cell = {"cell_type": kind, "metadata": {}, "source": lines}
        if kind == "code":
            cell.update(execution_count=None, outputs=[])
        out.append(cell)
    return {
        "cells": out,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


if __name__ == "__main__":
    src, dst = sys.argv[1], sys.argv[2]
    with open(src) as f:
        nb = to_nb(parse(f.read()))
    with open(dst, "w") as f:
        json.dump(nb, f, indent=1)
    print(f"wrote {dst} ({len(nb['cells'])} cells)")
