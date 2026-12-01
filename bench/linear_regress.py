"""Rebuilds the approved linear charts and compares them with the approved PDFs.

    python -I bench/linear_regress.py SOURCES APPROVED [slug ...]

SOURCES holds the labelled '(bass notes).pdf' charts named in
bench-data/linear/songs.tsv; APPROVED holds the linear charts that were checked
by eye, named after the titles. The rebuilt charts go to bench-data/linear/out.
Labelling is skipped: the labelled PDFs are linearized as they are.

Page renders differ by a pixel here and there from the ones the approved charts
were made from, so small differences are expected; look at the pages listed.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np
import pymupdf
from PIL import Image, ImageFilter

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from chart_labeler.linear import linearize, parse  # noqa: E402

DATA = ROOT / "bench-data" / "linear"
OUT = DATA / "out"


REACH = 4  # px at 100 dpi: ink this close to ink on the other page counts as the same


def page_images(path: Path) -> list[Image.Image]:
    """Black print of each page (dark is ink). Red letters are left out: pdftoppm,
    which rendered the approved charts' sources, drew them in a lighter font."""
    out = []
    for page in pymupdf.open(path):
        pix = page.get_pixmap(dpi=100)
        a = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, 3).astype(int)
        black = (a.max(2) < 128) | ((a.max(2) - a.min(2) < 60) & (a.min(2) < 128))
        out.append(Image.fromarray(np.where(black, 0, 255).astype(np.uint8)))
    return out


def unmatched(a: Image.Image, b: Image.Image) -> int:
    """Ink pixels of a with no ink of b nearby."""
    near_b = np.asarray(b.filter(ImageFilter.MinFilter(2 * REACH + 1))) < 128
    return int(((np.asarray(a) < 128) & ~near_b).sum())


def compare(a: Path, b: Path) -> str:
    pa, pb = page_images(a), page_images(b)
    if len(pa) != len(pb):
        return f"{len(pa)} pages, approved has {len(pb)}"
    changed = []
    for n, (x, y) in enumerate(zip(pa, pb), start=1):
        if x.size != y.size:
            changed.append(f"p{n}:size")
            continue
        new, lost = unmatched(x, y), unmatched(y, x)
        if new > 40 or lost > 40:
            changed.append(f"p{n}:+{new}/-{lost}")
    return "same" if not changed else "changed " + " ".join(changed)


def main() -> None:
    sources, approved = Path(sys.argv[1]), Path(sys.argv[2])
    only = set(sys.argv[3:])
    OUT.mkdir(parents=True, exist_ok=True)
    for slug, file, title in csv.reader(open(DATA / "songs.tsv"), delimiter="\t"):
        if only and slug not in only:
            continue
        src = sources / file
        if not src.exists():
            print(f"{slug}: source missing")
            continue
        spec = parse((DATA / "specs" / f"{slug}.txt").read_text())
        dst = OUT / f"{title}.pdf"
        linearize(src, dst, spec, title, OUT / ".work" / slug)
        ref = approved / dst.name
        print(f"{slug}: {compare(dst, ref) if ref.exists() else 'no approved chart'}", flush=True)


if __name__ == "__main__":
    main()
