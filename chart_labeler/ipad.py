"""Pages in the shape of an iPad's screen, with the music as large as the screen allows.

A chart keeps its own page order here (linear charts are laid out for the screen by
chart_labeler.linear.compose). Each page is trimmed to its music, which leaves out the
paper's margins and the publisher's footer, and the whole song gets one zoom, with one
screen per page.

The PDF's own drawing is placed, not a picture of it, so it stays sharp. Scans are the
exception: they are straightened first.
"""

from __future__ import annotations

import io
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pymupdf

from chart_labeler.linear import Pages, load_pages
from chart_labeler.linear.compose import BLANK, DPI, Chart
from chart_labeler.linear.layout import deskew, regroup
from chart_labeler.linear.spec import Spec

PORTRAIT = (1668, 2388)  # the 11-inch iPad's screen, in pixels
PPI = 264  # pixels per inch of every full-size iPad
MARGIN = 5  # points
SCAN_DPI = 300
PAD = 4  # layout pixels kept above and below the outermost print
ASIDE = 100  # layout pixels that a title may stick out beside the music
REACH = 3.2  # staff heights from the outer staves within which print belongs to the music
FOOTER = re.compile(r"copyright|©|\(c\) ?\d|all rights reserved|authorized for use|musicnotes|used by permission"
                    r"|https?://|www\.", re.I)


@dataclass
class Strip:
    """A region of a chart's page, in points."""

    page: int  # from 1
    rect: pymupdf.Rect
    music: bool = True


def _clean(ink: np.ndarray, labels: np.ndarray, x0: int, x1: int, picture: bool) -> np.ndarray:
    """The page's ink without specks and without the marks of scanning: shadows and punch
    holes beside the staves (which span x0 to x1), and what runs into the page's edge."""
    near = cv2.dilate(ink.astype(np.uint8), np.ones((7, 7), np.uint8))
    _, which, stats, _ = cv2.connectedComponentsWithStats(near)
    h, w = ink.shape
    size = np.bincount(which[ink], minlength=len(stats))
    x, y, cw, ch = stats[:, 0], stats[:, 1], stats[:, 2], stats[:, 3]
    edge = 20 if picture else 4
    touches = (x <= edge) | (y <= edge) | (x + cw >= w - edge) | (y + ch >= h - edge)
    music = (x + cw > x0 + 10) & (x < x1 - 10) & (y > edge) & (y + ch < h - edge)  # print that the paper's side cuts off
    drop = (size < 30) | (touches & (cw < 0.3 * w) & ~music)  # a wide one is music that reaches the edge
    if picture:
        beside = (x + cw <= x0 + 25) | (x >= x1)  # x0 leaves room for a brace
        hole = (size > 0.48 * cw * ch) & (np.minimum(cw, ch) > 25)
        shadow = (ch > 200) & (ch > 3 * cw)
        drop |= beside & (hole | shadow)
    names = labels.copy()
    names[:, :x0] = names[:, x1:] = False
    drop &= np.bincount(which[names & ink], minlength=len(stats)) < 20  # never a note name
    drop[0] = True
    return ink & ~drop[which]


def _runs(rows: np.ndarray, join: int = 6) -> list[tuple[int, int]]:
    """Runs of rows with ink, as (first, last); gaps shorter than join do not separate."""
    runs: list[list[int]] = []
    for y in np.flatnonzero(rows):
        if runs and y - runs[-1][1] <= join:
            runs[-1][1] = int(y)
        else:
            runs.append([int(y), int(y)])
    return [(a, b) for a, b in runs]


def _labels(im) -> np.ndarray:
    """Where the red and orange note names are."""
    a = np.asarray(im).astype(int)
    return (a[..., 0] > 170) & (a[..., 1] < 160) & (a[..., 2] < 110)


def _has_staff(ink: np.ndarray, x0: int, x1: int) -> bool:
    """Whether these rows hold staff lines that the layout detection did not report."""
    w = x1 - x0
    mid = ink[:, x0 + int(0.3 * w) : x0 + int(0.5 * w)]
    return mid.size > 0 and len(_runs(mid.mean(1) > 0.55, join=2)) >= 4


def _page_strip(chart: Chart, p: int, words: list) -> tuple[int, int, int, int]:
    """The region (x0, y0, x1, y1) of page p to show, in layout pixels."""
    systems = chart.systems[p]
    height, width = chart.ink[p].shape
    labels = _labels(chart.images[p])
    first, last = systems[0].staves[0], systems[-1].staves[-1]
    h = last.height

    # Across: the staves, and whatever is printed or written beside them.
    x0 = max(0, min(sy.x0 for sy in systems) - 30)
    x1 = min(width, max(sy.x1 for sy in systems) + 10)
    ink = _clean(chart.ink[p], labels, x0, x1, not chart.images[p].info.get("vector"))
    below = np.flatnonzero(labels[last.bot : last.bot + int(6 * h), x0:x1].sum(1))
    bottom = last.bot + (int(below[-1]) if len(below) else 0)
    beside = np.flatnonzero(ink[max(0, int(first.top - 2 * h)) : int(max(bottom, last.bot + h))].any(0))
    if len(beside):
        x0, x1 = min(x0, int(beside[0])), max(x1, int(beside[-1]) + 1)

    def text_of(a: int, b: int) -> str:
        return " ".join(w[4] for w in words if a <= (w[1] + w[3]) / 2 * DPI / 72 <= b).strip()

    def foreign(a: int, b: int) -> bool:
        """Print that is not part of the music: wider than it, or a publisher's line."""
        if ink[a : b + 1, : max(0, x0 - 10)].any() or ink[a : b + 1, x1 + 10 :].any():
            return True
        text = text_of(a, b)
        return bool(FOOTER.search(text)) or text.isdigit()  # a page number

    runs = _runs(ink.sum(1) > BLANK)
    y1 = bottom
    for a, b in runs:
        if b <= y1:
            continue
        if a > y1 + 6 and (a > last.bot + REACH * h or foreign(a, b)):
            break
        y1 = b
    if _has_staff(ink[y1 + 1 :], x0, x1):
        y1 = runs[-1][1]
    y0 = first.top
    for a, b in reversed(runs):
        if a >= y0:
            continue
        if b < y0 - 6 and foreign(a, b) and b < first.top - h:
            # A title may be wider than the music; a web address or page number is left out.
            across = np.flatnonzero(ink[a : b + 1].any(0))
            text = text_of(a, b)
            if FOOTER.search(text) or text.isdigit() or across[0] < x0 - ASIDE or across[-1] > x1 + ASIDE:
                break
            x0, x1 = min(x0, int(across[0])), max(x1, int(across[-1]) + 1)
        y0 = a
    if _has_staff(ink[:y0], x0, x1):
        y0 = runs[0][0]
    return x0, y0 - PAD, x1, y1 + 1 + PAD


def _regroup(chart: Chart) -> None:
    """Joins the staves of systems that the layout detection left apart.

    Faint braces make it split a system. Most systems of a song have the same number of
    staves, so a page that divides evenly into that number is taken to consist of such
    systems, unless that would separate staves that were found joined. Otherwise, staves
    without note names are joined to named ones below them: a vocal line and its piano.
    """
    count = Counter(len(sy.staves) for systems in chart.systems.values() for sy in systems)
    if not count:
        return
    usual = max(count, key=lambda n: (n * count[n], n))  # the size that most staves are in
    largest = max(3, usual)
    for p, systems in chart.systems.items():
        if chart.images[p].info.get("systems"):
            continue  # known from the page's drawing
        sizes = [len(sy.staves) for sy in systems]
        staves = [s for sy in systems for s in sy.staves]
        wanted = set(range(usual, sum(sizes) + 1, usual))
        if usual > 1 and sum(sizes) % usual == 0 and wanted < set(np.cumsum(sizes).tolist()):
            chart.systems[p] = regroup(staves, [usual] * len(wanted))
            continue
        labels = _labels(chart.images[p])
        named = []
        for sy, nxt in zip(systems, systems[1:] + [None]):
            low, end = sy.staves[-1].bot, nxt.staves[0].top if nxt else sy.staves[-1].bot + int(3 * sy.staves[0].height)
            named.append(labels[low:end, sy.x0 : sy.x1].sum() > 30)
        joined: list[int] = []
        open_ = False  # whether the last group still waits for its named staves
        for n, has in zip(sizes, named):
            if open_ and has and joined[-1] + n <= largest:
                joined[-1] += n
            else:
                joined.append(n)
            open_ = not has
        if len(joined) < len(sizes):
            chart.systems[p] = regroup(staves, joined)


def _straightened(doc: pymupdf.Document, angles: dict[int, float]) -> pymupdf.Document:
    """A scan's pages as level pictures of the same size."""
    out = pymupdf.open()
    for n, page in enumerate(doc, start=1):
        pix = page.get_pixmap(dpi=SCAN_DPI, alpha=False)
        buffer = io.BytesIO()
        deskew(pix.pil_image(), angles[n]).save(buffer, format="JPEG", quality=90)
        out.new_page(width=page.rect.width, height=page.rect.height).insert_image(page.rect, stream=buffer.getvalue())
    return out


def strips(doc: pymupdf.Document, loaded: Pages) -> list[Strip]:
    """The regions of the chart in reading order. A page where no staff was found is
    kept whole, except the licence page that Musicnotes puts in front."""
    chart = Chart(loaded.images, Spec(scan=loaded.scan), loaded.scan)
    _regroup(chart)
    k = 72 / DPI
    out = []
    for p, page in enumerate(doc, start=1):
        if not chart.systems[p]:
            if p == 1 and len(doc) > 1 and "Published Under License From" in " ".join(page.get_text().split()):
                continue
            out.append(Strip(p, page.rect, music=False))
            continue
        words = [] if loaded.scan else page.get_text("words")
        out.append(Strip(p, pymupdf.Rect(*(v * k for v in _page_strip(chart, p, words))) & page.rect))
    return out


def arrange(parts: list[Strip], width: float, height: float) -> list[tuple[Strip, pymupdf.Rect]]:
    """Places each strip on a screen of the given size (points), all music at one zoom:
    the largest at which the music fills the width and every page fits its screen."""
    w, h = width - 2 * MARGIN, height - 2 * MARGIN
    music = [s.rect for s in parts if s.music]
    # One page with a mark far out in its margin is made smaller by itself.
    usual = float(np.median([r.width for r in music])) if music else w
    zoom = min([w / max([r.width for r in music if r.width <= 1.06 * usual], default=w)]
               + [h / r.height for r in music])
    out = []
    for s in parts:
        fits = min(w / s.rect.width, h / s.rect.height)
        z = min(zoom, fits) if s.music else fits
        sw, sh = s.rect.width * z, s.rect.height * z
        x = (width - sw) / 2
        out.append((s, pymupdf.Rect(x, MARGIN, x + sw, MARGIN + sh)))
    return out


def fit(src: Path, dst: Path) -> int:
    """Writes the chart src to dst on pages of the iPad's shape; returns their number."""
    doc = pymupdf.open(src)
    doc.bake()  # highlighter and pen marks are annotations, which placing a page leaves out
    for page in doc:
        if page.rotation:
            page.remove_rotation()
    loaded = load_pages(doc)
    parts = strips(doc, loaded)
    if loaded.scan:
        doc = _straightened(doc, loaded.angles)
    width, height = (v * 72 / PPI for v in PORTRAIT)
    out = pymupdf.open()
    screens = arrange(parts, width, height)
    for strip, rect in screens:
        out.new_page(width=width, height=height).show_pdf_page(rect, doc, strip.page - 1, clip=strip.rect)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".part")
    out.save(tmp, garbage=3, deflate=True)
    tmp.replace(dst)
    return len(screens)
