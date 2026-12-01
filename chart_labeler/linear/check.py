"""Checks a composed linear chart for crops that lose something, and fixes what it can.

* Lyrics: a word of the chart's text that falls between the kept strips of its
  system, or across a strip's edge, was cut off.
* Note names: a red (or orange) letter under the bass staff that is not wholly
  inside the bass strip was clipped, and may show up in the next system's row.
* Overlap: two strips of one page that share rows show that music twice; the
  lower one is made to start where the upper one ends.

A cut-off word or letter is fixed by moving the strip's edge past it, which is
what a `cut` line of the spec does; the fix is refused when the edge would run
into a dropped staff, and the problem is reported instead.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

from chart_labeler.linear.compose import Chart, Segment

PAD = 4  # px beyond a word or letter that the strip should reach
NOT_LYRICS = {"rit", "rall", "tempo", "poco", "cresc", "decresc", "dim", "accel", "legato", "molto", "fine",
              "coda", "simile", "sim", "freely", "slowly", "steadily", "swing", "rubato", "colla", "voce", "ped",
              "allarg", "allargando", "rallentando", "ritardando", "ritard", "atempo", "espressivo", "dolce"}
_CHORD = re.compile(r"^\(?[A-G][#b♭♯]?(m|maj|min|dim|sus|add|aug|M|\d|/|[A-G]|[#b♭♯]|\(|\)|o|ø|\+)*\)?$")
_NOTE = re.compile(r"^[A-G][b#]?$")


@dataclass
class Issue:
    kind: str  # lyrics, letters, overlap
    page: int
    system: int
    staff: int  # the kept staff whose strip should grow
    text: str  # what was cut off, for the report
    fix: tuple[float | None, float | None] | None = None  # cut (top, bottom) that keeps it, if allowed

    def spec_line(self) -> str | None:
        if self.fix is None:
            return None
        top, bot = ("-" if v is None else f"{v:.2f}" for v in self.fix)
        return f"cut p{self.page}s{self.system}k{self.staff}: {top} {bot}"


def _played(chart: Chart, items) -> list[tuple[int, int, int, int]]:
    """Each played system once, with the widest x range it is played over."""
    spans: dict[tuple[int, int], list[int]] = {}
    for it in items:
        if isinstance(it, Segment):
            xa, xb = chart.xspan(it)
            sp = spans.setdefault((it.page, it.system), [xa, xb])
            sp[0], sp[1] = min(sp[0], xa), max(sp[1], xb)
    return [(p, s, xa, xb) for (p, s), (xa, xb) in spans.items()]


def page_words(chart: Chart, doc) -> dict[int, list]:
    """Words of each page with their boxes in layout pixels: the PDF's own words, or OCR
    boxes for scans and pages without text."""
    from chart_labeler.linear.compose import DPI
    from chart_labeler.linear.draft import has_text, ocr_lines

    k = DPI / 72
    out = {}
    for n, page in enumerate(doc, start=1):
        words = [] if chart.scan else [(w[4], (w[0] * k, w[1] * k, w[2] * k, w[3] * k)) for w in page.get_text("words")]
        if not has_text(words):
            words = [(t, b) for t, b in ocr_lines(chart.images[n])]
        out[n] = words
    return out


def is_lyric(word: str) -> bool:
    letters = re.sub(r"[^A-Za-z]", "", word)
    if len(letters) < 2 or _NOTE.match(word) or _CHORD.match(word):
        return False
    tokens = {re.sub(r"[^a-z]", "", t) for t in word.lower().split()}
    if tokens & NOT_LYRICS or not re.search(r"[aeiouy]", letters.lower()):
        return False  # a tempo or expression mark (OCR reads a whole line as one word)
    return bool(re.search(r"[a-z]", word))


def _grow(chart: Chart, p: int, s: int, k: int, y_top: float, y_bot: float, current: tuple[int, int]):
    """The cut (in staff heights) that stretches staff k's strip over y_top..y_bot, or None
    when that would reach into a staff that is not kept."""
    st = chart.systems[p][s].staves
    h = st[0].height
    t = st[k]
    keep = chart.keep_for(p, s)
    top, bot = None, None
    if y_bot > current[1]:
        limit = st[k + 1].top - 0.1 * h if k + 1 < len(st) and k + 1 not in keep else None
        if limit is not None and y_bot + PAD > limit:
            return None
        bot = (y_bot + PAD - t.bot) / h
    if y_top < current[0]:
        limit = st[k - 1].bot + 0.1 * h if k > 0 and k - 1 not in keep else None
        if limit is not None and y_top - PAD < limit:
            return None
        top = (y_top - PAD - t.top) / h
    return top, bot


def _ink_rows(chart: Chart, p: int, box) -> tuple[int, int] | None:
    """The rows a word's printed ink spans: text and OCR boxes are taller than the letters."""
    x0, y0, x1, y1 = (int(round(v)) for v in box)
    a = np.asarray(chart.images[p])[max(0, y0):y1, max(0, x0):x1].astype(int)
    if a.size == 0:
        return None
    black = (a.max(2) < 140) & (a.max(2) - a.min(2) < 60)
    rows = np.flatnonzero(black.sum(1) >= 2)
    if not len(rows):
        return None
    return max(0, y0) + int(rows[0]), max(0, y0) + int(rows[-1]) + 1


def lyric_issues(chart: Chart, items, words: dict[int, list]) -> list[Issue]:
    """Words of the lyrics that fall outside, or across the edge of, the kept strips."""
    out = []
    for p, s, xa, xb in _played(chart, items):
        st = chart.systems[p][s].staves
        h = st[0].height
        keep = chart.keep_for(p, s)
        bands = chart.bands(p, s)
        lo, hi = st[0].top - 1.0 * h, st[-1].bot + 1.0 * h
        for text, box in words.get(p, []):
            x0, _, x1, _ = box
            cx = (x0 + x1) / 2
            if not xa <= cx <= xb or not is_lyric(text):
                continue
            rows = _ink_rows(chart, p, box)
            if rows is None:
                continue
            y0, y1 = rows
            cy = (y0 + y1) / 2
            if not lo <= cy <= hi or any(b0 <= y0 and y1 <= b1 for b0, b1, _ in bands):
                continue
            # Lyrics hang below the staff they are sung to: the nearest kept staff above.
            above = [j for j, k in enumerate(keep) if st[k].top < cy]
            if not above:
                continue
            j = above[-1]
            k = keep[j]
            if cy > st[k].bot + 2.5 * h or any(st[d].top - 0.25 * h <= cy <= st[d].bot + 0.25 * h
                                                for d in range(len(st)) if d not in keep):
                continue  # far below the staff, or text of a dropped staff
            out.append(Issue("lyrics", p, s, k, text, _grow(chart, p, s, k, y0, y1, bands[j][:2])))
    return _merge(out)


def _blobs(mask: np.ndarray, height: float | None = None) -> list[tuple[int, int, int, int]]:
    """Boxes (x0, y0, x1, y1) of connected ink, letters of one name joined.

    Given a staff height, only letter-sized boxes dense with ink are kept, not the
    speckle of a coloured paper or a scan's noise.
    """
    import cv2

    joined = cv2.dilate(mask.astype(np.uint8), np.ones((3, 7), np.uint8))
    n, _, stats, _ = cv2.connectedComponentsWithStats(joined)
    out = []
    for x, y, w, h, area in stats[1:]:
        if area < 30:
            continue
        if height is not None:
            density = mask[y : y + h, x : x + w].mean()
            if not (0.2 * height <= h <= 1.0 * height and density >= 0.15):
                continue
        out.append((x, y, x + w, y + h))
    return out


def letter_issues(chart: Chart, items) -> list[Issue]:
    """Note names under a bass staff that the bass strip does not wholly hold."""
    out = []
    for p, s, xa, xb in _played(chart, items):
        sy = chart.systems[p][s]
        keep = chart.keep_for(p, s)
        k = len(sy.staves) - 1
        if k not in keep:
            continue
        t, h = sy.staves[k], sy.staves[0].height
        b0, b1, _ = chart.bands(p, s)[keep.index(k)]
        y_lo, y_hi = int(t.top), int(t.bot + 2.6 * h)  # names sit under their notes, not further
        if s + 1 < len(chart.systems[p]):
            y_hi = min(y_hi, chart.systems[p][s + 1].staves[0].top)
        a = np.asarray(chart.images[p])[y_lo:y_hi, max(0, xa):xb].astype(int)
        r, g, b = a[..., 0], a[..., 1], a[..., 2]
        coloured = ((r > 160) & (g < 130) & (b < 130) & (r - g > 60)) | ((r > 200) & (g > 100) & (g < 190) & (b < 90))
        for x0, y0, x1, y1 in _blobs(coloured, h):
            y0, y1 = y0 + y_lo, y1 + y_lo
            if y1 - 2 <= b1 or y0 < t.bot:
                continue  # inside the strip, or a mark in the staff rather than a name below it
            out.append(Issue("letters", p, s, k, f"note names at x {x0 + max(0, xa)}",
                             _grow(chart, p, s, k, y0, y1, (b0, b1))))
    return _merge(out)


def overlap_issues(chart: Chart, items) -> list[Issue]:
    """Strips of neighbouring played systems that share rows (within a system, compose
    prevents it)."""
    played = {(p, s) for p, s, _, _ in _played(chart, items)}
    out = []
    for p, s in sorted(played):
        if (p, s + 1) not in played:
            continue
        bottom = chart.bands(p, s)[-1][1]
        top = chart.bands(p, s + 1)[0][0]
        if bottom > top + 2:
            # The lower line starts where the upper one ends.
            k = chart.keep_for(p, s + 1)[0]
            st = chart.systems[p][s + 1].staves
            out.append(Issue("overlap", p, s + 1, k, f"{bottom - top} px shared with the line above",
                             ((bottom - st[k].top) / st[0].height, None)))
    return out


def _merge(issues: list[Issue]) -> list[Issue]:
    """One issue per strip, with the fix that covers all its words or letters."""
    by: dict[tuple[str, int, int, int], Issue] = {}
    for it in issues:
        key = (it.kind, it.page, it.system, it.staff)
        if key not in by:
            by[key] = it
            continue
        old = by[key]
        old.text += " " + it.text
        if old.fix is None or it.fix is None:
            old.fix = None
        else:
            old.fix = tuple(None if a is None and b is None else min(v for v in (a, b) if v is not None) if i == 0
                            else max(v for v in (a, b) if v is not None) for i, (a, b) in enumerate(zip(old.fix, it.fix)))
    return list(by.values())


def check(chart: Chart, items, words: dict[int, list]) -> list[Issue]:
    return lyric_issues(chart, items, words) + letter_issues(chart, items) + overlap_issues(chart, items)


def fix(chart: Chart, words: dict[int, list], rounds: int = 3) -> tuple[list[Issue], list[Issue]]:
    """Applies the fixes the checks suggest to the chart's spec until nothing more can be fixed.

    Returns the issues fixed and those left.
    """
    fixed: list[Issue] = []
    for _ in range(rounds):
        issues = check(chart, chart.items, words)
        todo = [i for i in issues if i.fix is not None]
        if not todo:
            return fixed, issues
        for it in todo:
            key = (it.page, it.system, it.staff)
            top, bot = chart.spec.cut.get(key, (None, None))
            if it.kind == "overlap":  # the top edge moves down, whatever it was
                chart.spec.cut[key] = (it.fix[0], bot)
                continue
            new_top = it.fix[0] if top is None else (top if it.fix[0] is None else min(top, it.fix[0]))
            new_bot = it.fix[1] if bot is None else (bot if it.fix[1] is None else max(bot, it.fix[1]))
            chart.spec.cut[key] = (new_top, new_bot)
        fixed += todo
    return fixed, check(chart, chart.items, words)
