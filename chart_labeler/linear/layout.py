"""Finds staves, systems and barlines on 200 dpi page images.

Coordinates are pixels of the page image. A system is a group of staves played
together (vocal + piano, say), joined at the left by a brace or barline.

A page drawn with a music font (from notation software) gives its staves and
barlines exactly; render_pages finds them in the PDF's drawing
(chart_labeler.vector.page_systems) and detect_page takes them from there.
Other born-digital pages have straight staff lines that run across the page, so a
staff line is a row that is mostly ink. Scanned pages curve, so scan staves are
found from central strips and measured outwards.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np
from PIL import Image


@dataclass
class Staff:
    top: int  # y of the top line
    bot: int  # y of the bottom line
    x0: int
    x1: int
    sp: float  # distance between staff lines

    @property
    def height(self) -> float:
        return 4 * self.sp


@dataclass
class System:
    staves: list[Staff]
    bars: list[tuple[int, int]] = field(default_factory=list)  # barline x ranges, system start excluded

    @property
    def x0(self) -> int:
        return min(t.x0 for t in self.staves)

    @property
    def x1(self) -> int:
        return max(t.x1 for t in self.staves)


def dark_mask(im: Image.Image) -> np.ndarray:
    """Black print only: red labels and blue annotations are left out.

    On a page rendered from vector drawing (marked by render_pages), grey counts as
    black too: a thin staff line or barline that falls between two rows of pixels is
    drawn as two grey rows. A scanned page's grey is paper and noise.
    """
    a = np.asarray(im.convert("RGB")).astype(int)
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    level = 200 if im.info.get("vector") else 140
    return (r < level) & (g < level) & (b < level) & (np.abs(r - g) < 50) & (np.abs(r - b) < 50)


def _line_rows(rows: np.ndarray, threshold: float, join: int) -> list[list[int]]:
    lines: list[list[int]] = []
    for y in np.where(rows > threshold)[0]:
        if lines and y - lines[-1][1] <= join:
            lines[-1][1] = int(y)
        else:
            lines.append([int(y), int(y)])
    return lines


def find_staves(m: np.ndarray) -> list[Staff]:
    """Five evenly spaced rows that are mostly ink make a staff."""
    width = m.shape[1]
    rows = m.sum(1)
    lines = _line_rows(rows, 0.35 * width, 1)
    # A beam lying along a staff line thickens it; the line is the rows with the most ink.
    for line in lines:
        a, b = line
        full = np.flatnonzero(rows[a : b + 1] >= 0.9 * rows[a : b + 1].max())
        line[:] = [a + int(full[0]), a + int(full[-1])]
    ys = [(a + b) / 2 for a, b in lines]
    staves = []
    i = 0
    while i + 4 < len(ys):
        d = np.diff(ys[i : i + 5])
        if d.min() > 6 and d.max() - d.min() <= 3 and d.max() < 40:
            xs = np.where(m[int(ys[i + 2])])[0]  # extent from the middle line's longest run
            runs, start = [], xs[0]
            for a, b in zip(xs, xs[1:]):
                if b - a > 3:
                    runs.append((start, a))
                    start = b
            runs.append((start, xs[-1]))
            x0, x1 = max(runs, key=lambda r: r[1] - r[0])
            staves.append(Staff(lines[i][0], lines[i + 4][1], int(x0), int(x1), float(d.mean())))
            i += 5
        else:
            i += 1
    return staves


def connected(m: np.ndarray, a: Staff, b: Staff) -> bool:
    """Whether a vertical line at the left edge joins staff a to staff b below it."""
    x0 = min(a.x0, b.x0)
    for x in range(x0 - 3, x0 + 8):
        if m[a.top : b.bot + 1, x].mean() > 0.97:
            return True
    return False


def barlines(m: np.ndarray, system: System) -> list[tuple[int, int]]:
    """Columns that are ink through the full height of every staff of the system."""
    st = system.staves
    x0, x1 = max(s.x0 for s in st), min(s.x1 for s in st)
    if x1 <= x0:
        return []
    ok = np.ones(x1 - x0 + 1, bool)
    for s in st:
        ok &= m[s.top : s.bot + 1, x0 : x1 + 1].mean(0) > 0.96
    groups: list[list[int]] = []
    for x in np.where(ok)[0] + x0:
        if groups and x - groups[-1][1] <= 14:
            groups[-1][1] = int(x)
        else:
            groups.append([int(x), int(x)])
    out = []
    for a, b in groups:
        if a <= x0 + 12:
            continue  # the line that starts the system
        # A barline (or the two lines of a double or repeat barline) stands alone: beside
        # and between its lines the staff is mostly blank, unlike the strokes of a time
        # signature's digits or a stack of noteheads.
        others = [x for x in range(a - 4, b + 5) if x0 <= x <= x1 and not ok[x - x0]]
        if any(np.mean([m[s.top : s.bot + 1, x].mean() for s in st]) > 0.5 for x in others):
            continue
        out.append((a, b))
    return _through_gaps(m, st, out, x1)


def _through_gaps(m: np.ndarray, staves: list[Staff], bars: list[tuple[int, int]], x1: int) -> list[tuple[int, int]]:
    """The bars without the stems of chords that happen to cross every staff: where the line that
    ends the system runs on between two staves, as in piano music, every barline does."""
    if not bars or bars[-1][1] < x1 - 30:
        return bars
    for above, below in zip(staves, staves[1:]):
        gap = m[above.bot + 1 : below.top]
        if not len(gap):
            continue
        joined = [gap[:, a : b + 1].mean(0).max() > 0.9 for a, b in bars]
        if joined[-1]:
            bars = [bar for bar, j in zip(bars, joined) if j]
    return bars


def systems_in_pixels(drawn: list, k: float) -> list[System]:
    """Systems from a page's drawing (chart_labeler.vector.page_systems, in points), in pixels.

    Barlines closer than a few pixels (a double or repeat barline) are one.
    """
    out = []
    for staves, xs in drawn:
        sy = System([Staff(round(st.top * k), round(st.bot * k), round(st.x0 * k), round(st.x1 * k), st.sp * k)
                     for st in staves])
        for x in xs:
            x = round(x * k)
            if sy.bars and x - sy.bars[-1][1] <= 14:
                sy.bars[-1] = (sy.bars[-1][0], x)
            else:
                sy.bars.append((x, x))
        out.append(sy)
    return out


def detect_page(im: Image.Image) -> list[System]:
    """The page's systems: from its drawing when render_pages found it drawn with a music
    font, else from the image."""
    drawn = im.info.get("systems")
    if drawn:
        return [System([replace(t) for t in sy.staves], list(sy.bars)) for sy in drawn]
    m = dark_mask(im)
    systems: list[System] = []
    for s in find_staves(m):
        if systems and connected(m, systems[-1].staves[-1], s):
            systems[-1].staves.append(s)
        else:
            systems.append(System([s]))
    for sy in systems:
        sy.bars = barlines(m, sy)
    return systems


# ---------------------------------------------------------------- scans

def scan_dark(im: Image.Image) -> np.ndarray:
    a = np.asarray(im.convert("RGB")).astype(int)
    return (a.max(2) < 170) & ((a.max(2) - a.min(2)) < 60)


def find_scan_staves(m: np.ndarray, align: bool = True) -> list[Staff]:
    """Staves of a scanned page, top to bottom.

    With align, staves get the page's common left and right edge (see align_edges).
    """
    height, width = m.shape
    strips: list[list[Staff]] = []
    for xa, xb in ((0.30, 0.50), (0.50, 0.70)):
        lines = _line_rows(m[:, int(width * xa) : int(width * xb)].mean(1), 0.55, 2)
        ys = [(a + b) / 2 for a, b in lines]
        found, i = [], 0
        while i + 4 < len(ys):
            d = np.diff(ys[i : i + 5])
            if d.min() > 7 and d.max() - d.min() <= 4 and d.max() < 30:
                found.append(Staff(lines[i][0], lines[i + 4][1], 0, 0, float(d.mean())))
                i += 5
            else:
                i += 1
        strips.append(found)
    # The strip that found most, plus staves only the other one found (lines curve,
    # and a lyric or beam can break a line in one strip).
    strips.sort(key=len, reverse=True)
    best = list(strips[0])
    for t in strips[1]:
        if not any(abs(t.top - b.top) < b.height for b in best):
            best.append(t)
    best.sort(key=lambda t: t.top)
    for t in best:
        # Walk out from the centre while the five lines continue and the spaces stay clear.
        sp = (t.bot - t.top) / 4
        line_ink = np.zeros(width, int)
        gap_ink = np.zeros(width, int)
        for k in range(5):
            y = int(round(t.top + k * sp))
            line_ink += m[max(0, y - 2) : y + 3].max(0)
        for k in range(4):
            y = int(round(t.top + (k + 0.5) * sp))
            gap_ink += m[y - 1 : y + 2].min(0)
        ok = (line_ink >= 4) & (gap_ink <= 2)

        def walk(step: int) -> int:
            x = last = width // 2
            miss = 0
            while 0 <= x < width and miss < 75:
                if ok[x]:
                    last, miss = x, 0
                else:
                    miss += 1
                x += step
            return last

        t.x0, t.x1 = int(walk(-1)), int(walk(1))
    return align_edges(best) if align else best


def align_edges(staves: list[Staff]) -> list[Staff]:
    """Copies of the staves of a page with a shared right edge, and the page's left edge for
    any staff that came out much narrower on the left (its walk stopped at a clef or brace)."""
    out = [replace(t) for t in staves]
    if out:
        left = int(np.percentile([t.x0 for t in out], 10))
        right = max(t.x1 for t in out)
        for t in out:
            t.x0 = min(t.x0, left) if t.x0 > left + 150 else t.x0
            t.x1 = right
    return out


SPLIT = 0.3  # brace score below which two staves are taken to be in different systems
JOINED = 0.3  # a system of several staves has at least one join scoring this much


def _brace_score(m: np.ndarray, a: Staff, b: Staff) -> float:
    """How much of the gap between staves a and b a vertical line at their left edge covers."""
    if b.top <= a.bot:
        return 1.0
    x0 = min(a.x0, b.x0)
    best = 0.0
    for x in range(max(1, x0 - 25), x0 + 12):
        best = max(best, float(m[a.bot : b.top + 1, x - 1 : x + 2].max(1).mean()))
    return best


def group_sizes(scores: list[float]) -> list[int]:
    """Staves per system, from the brace score between each pair of neighbouring staves.

    Piano staves are braced together, but a vocal staff above them often is not,
    so it comes out alone. When that happens the page is assumed to repeat one
    system shape (perhaps after a different first system), if a shape fits.
    """
    n = len(scores) + 1
    sizes = [1]
    for s in scores:
        if s < SPLIT:
            sizes.append(1)
        else:
            sizes[-1] += 1
    if 1 not in sizes or set(sizes) == {1}:
        return sizes

    def fits(pattern: list[int]) -> bool:
        i = 0
        for k, c in enumerate(pattern):
            if c > 1 and max(scores[i : i + c - 1]) < JOINED:
                return False
            if k < len(pattern) - 1 and scores[i + c - 1] >= SPLIT:
                return False
            i += c
        return True

    patterns = [[c] * (n // c) for c in range(2, 5) if n % c == 0]
    patterns += [[f] + [c] * ((n - f) // c) for f in range(1, 5) for c in range(2, 5)
                 if n > f and (n - f) % c == 0]
    return next((p for p in patterns if fits(p)), sizes)


def detect_scan_page(im: Image.Image) -> tuple[list[System], list[Staff]]:
    """Systems of a scanned page, and all its staves (aligned, ungrouped). Barlines are not
    detected on scans.

    Braces are looked for at each staff's own left edge: aligning first would move
    the edge of an indented first system away from its brace.
    """
    m = scan_dark(im)
    found = find_scan_staves(m, align=False)
    if not found:
        return [], []
    sizes = group_sizes([_brace_score(m, a, b) for a, b in zip(found, found[1:])])
    staves = align_edges(found)
    return regroup(staves, sizes), staves


def regroup(staves: list[Staff], sizes: list[int]) -> list[System]:
    """Groups copies of staves (top to bottom) into systems of the given sizes; size 0 drops a staff.

    The staves of a system get the system's left and right edge.
    """
    systems, i = [], 0
    for c in sizes:
        if c == 0:
            i += 1
            continue
        group = [replace(t) for t in staves[i : i + c]]
        i += c
        x0, x1 = min(t.x0 for t in group), max(t.x1 for t in group)
        for t in group:
            t.x0, t.x1 = x0, x1
        systems.append(System(group))
    return systems


def skew_angle(im: Image.Image) -> float:
    """The rotation, in degrees counter-clockwise, that levels a scan's staff lines."""
    gray = im.convert("L")
    small = gray.resize((gray.width // 2, gray.height // 2))
    best = (0.0, 0.0)
    for angle in np.arange(-2.5, 2.51, 0.1):
        dark = np.asarray(small.rotate(angle, resample=Image.BILINEAR, fillcolor=255)) < 150
        score = float((dark.sum(1).astype(float) ** 2).sum())
        if score > best[0]:
            best = (score, float(angle))
    return best[1]


def deskew(im: Image.Image, angle: float | None = None) -> Image.Image:
    """Rotates a scan so its staff lines are level, and whitens the paper."""
    angle = skew_angle(im) if angle is None else angle
    out = im.convert("RGB").rotate(angle, resample=Image.BICUBIC, fillcolor=(255, 255, 255))
    arr = np.asarray(out).copy()
    arr[arr.min(2) > 200] = 255
    return Image.fromarray(arr)
