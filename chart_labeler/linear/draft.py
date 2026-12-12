"""Drafts a play-order spec from the marks printed on a chart.

Marks come from three places: homr's reading of the staves (repeat signs,
1st/2nd endings, barlines), the PDF's text layer (D.S., D.C., To Coda, Coda,
Fine, "play 3 times", "repeat and fade", and music-font segno/coda glyphs), and,
for scans, OCR of the page image. Each mark is placed at a bar of the detected
layout; the bars are then played through by the usual rules, and every jump
becomes a blue label in the spec.

Conventions followed when the chart does not say otherwise: a repeat is played
twice; a repeat already played is not taken again after a D.S. or D.C., and its
last ending is played; "repeat and fade" plays the loop twice, "repeat ad lib.
and fade" three times.
"""

from __future__ import annotations

import copy
import logging
import math
import re
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
from PIL import Image

from chart_labeler.linear.compose import DPI, Chart

REPEAT_START, REPEAT_END = "repeat_start", "repeat_end"
VOLTA = "volta"  # value: the ending's number; end: its last bar
SEGNO, CODA = "segno", "coda"  # targets
TO_CODA, DS, DC, FINE = "to_coda", "ds", "dc", "fine"  # act at the end of their bar
TIMES, FADE = "times", "fade"  # how often the next repeat is played


@dataclass
class Mark:
    kind: str
    bar: int  # global bar number, from 0
    value: int | str | None = None
    end: int | None = None  # last bar, for endings
    source: str = ""


@dataclass
class Bars:
    """Global bar numbers of a chart's systems, in page order."""

    places: list[tuple[int, int, int]]  # bar -> (page, system, bar in system)
    first: dict[tuple[int, int], int]  # (page, system) -> its first global bar

    @classmethod
    def of(cls, chart: Chart) -> Bars:
        places, first = [], {}
        for p, s in chart.order:
            first[(p, s)] = len(places)
            places += [(p, s, b) for b in range(chart.nbars(p, s))]
        return cls(places, first)

    def at(self, p: int, s: int, b: int) -> int:
        return self.first[(p, s)] + b

    def __len__(self) -> int:
        return len(self.places)


@dataclass
class Step:
    bar: int
    label: str | None = None  # a jump that lands on this bar


@dataclass
class Draft:
    spec: str
    marks: list[Mark]
    notes: list[str] = field(default_factory=list)  # what could not be followed, for the person to check


# ---------------------------------------------------------------- playing


def _ordinal(n: int) -> str:
    return f"{n}{'st' if n == 1 else 'nd' if n == 2 else 'rd' if n == 3 else 'th'}"


def play(n: int, marks: list[Mark], notes: list[str] | None = None) -> list[Step]:
    """The bars in the order they are played."""
    notes = [] if notes is None else notes
    starts = sorted({m.bar for m in marks if m.kind == REPEAT_START})
    ends = {m.bar: 2 for m in marks if m.kind == REPEAT_END}
    fades = set()
    for m in marks:
        if m.kind in (TIMES, FADE):
            # The count belongs to the first repeat end at or after the mark.
            later = [e for e in ends if e >= m.bar]
            if later:
                e = min(later)
                ends[e] = int(m.value) if m.kind == TIMES else 3 if m.value == "ad lib" else 2
                if m.kind == FADE:
                    fades.add(e)
    voltas = sorted((m for m in marks if m.kind == VOLTA), key=lambda m: m.bar)
    # Endings that follow one another form a group: 1st, 2nd, ...
    groups: list[list[Mark]] = []
    for v in voltas:
        if groups and v.bar <= (groups[-1][-1].end or groups[-1][-1].bar) + 1:
            groups[-1].append(v)
        else:
            groups.append([v])
    group_of = {v.bar: g for g in groups for v in g}

    def first(kind):
        found = sorted(m.bar for m in marks if m.kind == kind)
        return found[0] if found else None

    # A segno in the text layer is certain; of those found in the image, the best match.
    segnos = sorted((m for m in marks if m.kind == SEGNO), key=lambda m: (m.source != "text", -(m.value or 0)))
    segno = segnos[0].bar if segnos else None
    # The coda starts after the first To Coda.
    leave = first(TO_CODA)
    codas = sorted(m.bar for m in marks if m.kind == CODA)
    coda = next((b for b in codas if leave is None or b > leave), codas[-1] if codas else None)
    jumps = {m.bar: m for m in marks if m.kind in (DS, DC)}
    to_coda = {m.bar for m in marks if m.kind == TO_CODA}
    fine = {m.bar for m in marks if m.kind == FINE}

    taken: dict[int, int] = {}
    out: list[Step] = []
    i, jumped, label = 0, False, None
    for _ in range(20 * n + 100):  # a misread chart must not loop forever
        if i >= n:
            break
        g = group_of.get(i)
        if g is not None and g[0].bar == i:
            passes = 1 + sum(taken.get(e, 0) for e in ends if g[0].bar <= e <= (g[-1].end or g[-1].bar))
            if jumped and passes == 1 and any(e in taken for e in ends if e < g[0].bar):
                passes = len(g)  # back after a D.S./D.C.: the last ending
            want = next((v for v in g if v.value == passes), g[-1] if passes > 1 else g[0])
            if want is not g[0]:
                label = f"{_ordinal(int(want.value or len(g)))} ending" + (f" — {label}" if label else "")
                i = want.bar
        out.append(Step(i, label))
        label = None
        if jumped and i in fine:
            break
        if jumped and i in to_coda:
            if coda is None:
                notes.append("found To Coda but not the Coda it jumps to; played straight on")
            else:
                label, i = "Coda", coda
                continue
        if i in ends and taken.get(i, 0) < ends[i] - 1:
            taken[i] = taken.get(i, 0) + 1
            before = [e for e in ends if e < i]
            since = max(before) + 1 if before else 0
            back = max([s for s in starts if since <= s <= i], default=since)
            # The end of a 1st ending repeats from the repeat start before the endings.
            g = next((g for g in groups if g[0].bar <= i <= (g[-1].end or g[-1].bar)), None)
            if g is not None and back >= g[0].bar:
                back = max([s for s in starts if s < g[0].bar], default=0)
            what = "Repeat and fade" if i in fades else "Repeat"
            label = f"{what} — {_ordinal(taken[i] + 1)} time"
            i = back
            continue
        if i in jumps and not jumped:
            m = jumps[i]
            if m.kind == DS and segno is None:
                notes.append("found D.S. but not the sign it goes back to; played straight on")
            else:
                jumped = True
                target = segno if m.kind == DS else 0
                where = "the sign" if m.kind == DS else "the beginning"
                label, i = f"{'D.S.' if m.kind == DS else 'D.C.'} — back to {where}", target
                continue
        i += 1
    return out


# ---------------------------------------------------------------- spec text


def spec_text(title: str, steps: list[Step], bars: Bars, chart: Chart, extra: list[str]) -> str:
    """Spec lines for the played bars: runs of consecutive bars, with a label before each jump."""
    lines = [f"title: {title}", "scan" if chart.scan else "noscan", *extra]
    runs: list[tuple[str | None, int, int]] = []
    for st in steps:
        if runs and st.label is None and st.bar == runs[-1][2] + 1:
            runs[-1] = (runs[-1][0], runs[-1][1], st.bar)
        else:
            runs.append((st.label, st.bar, st.bar))
    for label, a, b in runs:
        if label:
            lines.append(f"# {label}")
        lines.append(_range(bars, chart, a, b))
    return "\n".join(lines) + "\n"


def _range(bars: Bars, chart: Chart, a: int, b: int) -> str:
    pa, sa, ba = bars.places[a]
    pb, sb, bb = bars.places[b]
    start = f"{pa}.{sa}" + ("" if ba == 0 else f".{ba}")
    end = f"{pb}.{sb}" + ("" if bb == chart.nbars(pb, sb) - 1 else f".{bb}")
    if (pa, sa) == (pb, sb) and ba == 0 and bb == chart.nbars(pb, sb) - 1:
        return f"{pa}.{sa}"
    if a == b:
        return f"{pa}.{sa}.{ba}"
    if start.count(".") == 1 and end.count(".") == 2:
        start += ".0"  # a range that ends mid-system must give its first bar
    if start.count(".") == 2 and end.count(".") == 1:
        end += f".{chart.nbars(pb, sb) - 1}"
    return f"{start}-{end}"


# ---------------------------------------------------------------- marks from homr


BARLINES = ("barline", "doublebarline", "bolddoublebarline", "repeatStart", "repeatEnd", "repeatEndStart")


def rotate_point(x: float, y: float, angle: float, size: tuple[int, int]) -> tuple[float, float]:
    """Where a point of a page image lands after deskew rotates the image by angle degrees."""
    cx, cy = size[0] / 2, size[1] / 2
    a = math.radians(angle)
    dx, dy = x - cx, y - cy
    return cx + dx * math.cos(a) + dy * math.sin(a), cy - dx * math.sin(a) + dy * math.cos(a)


def _match_staves(chart: Chart, p: int, staffs, angle: float) -> dict[tuple[int, int], list]:
    """homr's staves of a page, by (system, staff) of the layout."""
    size = chart.images[p].size
    out: dict[tuple[int, int], list] = {}
    for st in staffs:
        if not st.grid:
            continue
        x, lines = st.grid[len(st.grid) // 2]
        _, top = rotate_point(x, lines[0], angle, size)
        best = None
        for s, sy in enumerate(chart.systems[p]):
            for k, t in enumerate(sy.staves):
                d = abs(t.top - top)
                if d < t.height and (best is None or d < best[0]):
                    best = (d, s, k)
        if best:
            out.setdefault((best[1], best[2]), []).append(st)
    return out


def _token_x(tok, angle: float, size) -> float | None:
    if tok.xy is None:
        return None
    return rotate_point(tok.xy[0], tok.xy[1], angle, size)[0]


def homr_bars(chart: Chart, p: int, s: int, staffs: list, angle: float) -> list[int]:
    """Barline x positions of a system from homr, for systems where none were detected."""
    sy = chart.systems[p][s]
    size = chart.images[p].size
    xs = sorted(x for st in staffs for t in st.tokens if t.rhythm in BARLINES
                and (x := _token_x(t, angle, size)) is not None and sy.x0 + 40 < x < sy.x1 + 30)
    clusters: list[list[float]] = []
    for x in xs:
        if clusters and x - clusters[-1][-1] < 4 * sy.staves[0].height / 4 * 3:
            clusters[-1].append(x)
        else:
            clusters.append([x])
    need = max(1, len(staffs) // 2)
    bars = [int(np.median(c)) for c in clusters if len(c) >= need]
    return [x for x in bars if x < sy.x1 - 30]  # the system's end is a bar end already


def _bar_at(chart: Chart, p: int, s: int, x: float) -> int:
    """The bar of a system containing x."""
    edges = [b[0] for b in chart.systems[p][s].bars]
    return min(sum(1 for e in edges if x > e), chart.nbars(p, s) - 1)


def _boundary(chart: Chart, p: int, s: int, x: float) -> int:
    """The nearest bar boundary to x: 0 is the system's start, nbars its end."""
    sy = chart.systems[p][s]
    edges = [sy.x0] + [(a + b) / 2 for a, b in sy.bars]
    if not sy.bars or sy.bars[-1][1] < sy.staves[0].x1 - 30:
        edges.append(sy.x1)
    return int(np.argmin([abs(x - e) for e in edges]))


def homr_marks(chart: Chart, bars: Bars, staffs_by_page: dict[int, list], angles: dict[int, float]) -> list[Mark]:
    marks = []
    for p, staffs in staffs_by_page.items():
        if p not in chart.systems:
            continue
        size = chart.images[p].size
        angle = angles.get(p, 0.0)
        by_staff = _match_staves(chart, p, staffs, angle)
        for s, sy in enumerate(chart.systems[p]):
            read = [st for (ss, _), sts in by_staff.items() if ss == s for st in sts]
            if not read:
                continue
            seen: dict[tuple[str, int], int] = {}
            for st in read:
                found = set()
                for t in st.tokens:
                    x = _token_x(t, angle, size)
                    if x is None:
                        continue
                    # Repeat dots sit just inside the barline they belong to.
                    if t.rhythm in ("repeatStart", "repeatEndStart"):
                        found.add((REPEAT_START, _bar_at(chart, p, s, x + 15)))
                    if t.rhythm in ("repeatEnd", "repeatEndStart"):
                        found.add((REPEAT_END, _bar_at(chart, p, s, x - 15)))
                for f in found:
                    seen[f] = seen.get(f, 0) + 1
            need = 1 if len(read) <= 2 else 2
            for (kind, b), count in seen.items():
                if count >= need:
                    marks.append(Mark(kind, bars.first[(p, s)] + b, source="homr"))
    return marks


def glyph_marks(chart: Chart, bars: Bars, repeats_by_page: dict[int, list[tuple[str, float, float]]]) -> list[Mark]:
    """Repeat marks from a music font's repeat dots (chart_labeler.vector.repeat_signs, in points)."""
    k = DPI / 72
    found: set[tuple[str, int]] = set()
    for p, signs in repeats_by_page.items():
        if p not in chart.systems:
            continue
        for kind, x, y in signs:
            s = _system_at(chart, p, y * k)
            if s is None:
                continue
            if kind == "start":
                found.add((REPEAT_START, bars.first[(p, s)] + _bar_at(chart, p, s, x * k + 15)))
            else:
                found.add((REPEAT_END, bars.first[(p, s)] + _bar_at(chart, p, s, x * k - 15)))
    return [Mark(kind, bar, source="font") for kind, bar in sorted(found)]


def _number_voltas(marks: list[Mark]) -> list[Mark]:
    """Numbers endings that follow one another 1, 2, ...; each ends where the next begins
    or at the repeat end inside it."""
    voltas = sorted((m for m in marks if m.kind == VOLTA), key=lambda m: m.bar)
    ends = sorted(m.bar for m in marks if m.kind == REPEAT_END)
    number = 0
    for k, v in enumerate(voltas):
        prev = voltas[k - 1] if k else None
        joined = prev is not None and prev.end is not None and v.bar == prev.end + 1
        number = number + 1 if joined else 1
        v.value = number
        nxt = voltas[k + 1].bar if k + 1 < len(voltas) else None
        own_end = next((e for e in ends if e >= v.bar and (nxt is None or e < nxt)), None)
        if v.end is not None:
            pass  # the bracket's own length is known
        elif own_end is not None:
            v.end = own_end
        elif nxt is not None and nxt - v.bar <= 4:
            v.end = nxt - 1
        else:
            v.end = v.bar  # a last ending: one bar is all that is known
    return marks


# ---------------------------------------------------------------- endings from the image


def _runs(row: np.ndarray, min_len: int) -> list[tuple[int, int]]:
    """Runs of ink in a row at least min_len long, allowing one-pixel breaks."""
    padded = np.concatenate([[False], row, [False]])
    edges = np.flatnonzero(np.diff(padded.astype(np.int8)))
    runs: list[list[int]] = []
    for a, b in zip(edges[::2], edges[1::2]):
        if runs and a - runs[-1][1] <= 2:
            runs[-1][1] = b
        else:
            runs.append([a, b])
    return [(a, b) for a, b in runs if b - a >= min_len]


def bracket_marks(chart: Chart, bars: Bars) -> list[Mark]:
    """1st/2nd endings: a long straight line above a system with a hook down at its left end.

    A line at a system's start with no hook continues an ending from the line before.
    """
    marks: list[Mark] = []
    for p, systems in chart.systems.items():
        im = np.asarray(chart.images[p]).astype(int)
        black = im.max(2) < 140
        for s, sy in enumerate(systems):
            t = sy.staves[0]
            h, sp = t.height, t.sp
            y_lo = int(t.top - 4 * h)
            if s > 0:
                y_lo = max(y_lo, systems[s - 1].staves[-1].bot + 1)
            y_lo, y_hi = max(0, y_lo), int(t.top - 0.3 * sp)
            found: list[tuple[int, int, bool]] = []  # x0, x1, hooked
            y = y_lo
            while y < y_hi:
                for a, b in _runs(black[y, sy.x0 - 10 : sy.x1 + 10], int(3 * h)):
                    a, b = a + sy.x0 - 10, b + sy.x0 - 10
                    if any(abs(a - f[0]) < 10 and abs(b - f[1]) < 10 for f in found):
                        continue
                    below = black[y : int(y + 2.5 * sp), max(0, a - 3) : a + 6].any(1)
                    hooked = below[: int(1.4 * sp)].all()
                    thin = not black[y + 4 : y + 6, a + 10 : b - 10].mean() > 0.5  # not a beam or a filled box
                    if thin:
                        found.append((a, b, bool(hooked)))
                y += 1
            for a, b, hooked in sorted(found):
                start = _bar_at(chart, p, s, a + 10)
                end = bars.first[(p, s)] + _bar_at(chart, p, s, b - 10)
                if hooked:
                    marks.append(Mark(VOLTA, bars.first[(p, s)] + start, end=end, source="image"))
                elif start == 0 and marks and marks[-1].end == bars.first[(p, s)] - 1:
                    marks[-1].end = end  # the ending runs on into this line
    return marks


# ---------------------------------------------------------------- segno and coda signs


SIGNS = Path(__file__).resolve().parent / "signs"
SIGN_SCORE = {"segno": 0.62, "coda": 0.78}  # template match needed to count as a sign
SIGN_SIZES = (0.65, 0.75, 0.85, 0.95, 1.1)  # sign height, in staff heights


def _templates(name: str) -> list[np.ndarray]:
    return [255 - np.asarray(Image.open(f).convert("L"), dtype=np.float32) for f in sorted(SIGNS.glob(f"{name}-*.png"))]


def find_signs(chart: Chart, name: str) -> list[tuple[int, int, float, float, float]]:
    """Places where a segno or coda sign is printed near a system: (page, system, x, y, score)."""
    import cv2

    templates = _templates(name)
    found = []
    for p, systems in chart.systems.items():
        ink = 255 - np.asarray(chart.images[p].convert("L"), dtype=np.float32)
        for s, sy in enumerate(systems):
            t = sy.staves[0]
            h = t.height
            y0 = max(0, int(t.top - 4 * h))
            if s > 0:
                y0 = max(y0, systems[s - 1].staves[-1].bot + int(0.3 * h))
            y1 = int(t.top + 0.5 * h)
            x0, x1 = max(0, sy.x0 - 30), min(ink.shape[1], sy.x1 + 30)
            region = ink[y0:y1, x0:x1]
            hits = []
            for tpl in templates:
                for size in SIGN_SIZES:
                    th = max(8, int(size * h))
                    tw = max(4, round(tpl.shape[1] * th / tpl.shape[0]))
                    if th >= region.shape[0] or tw >= region.shape[1]:
                        continue
                    small = cv2.resize(tpl, (tw, th), interpolation=cv2.INTER_AREA)
                    res = cv2.matchTemplate(region, small, cv2.TM_CCOEFF_NORMED)
                    ys, xs = np.where(res >= SIGN_SCORE[name] - 0.15)
                    for yy, xx in zip(ys, xs):
                        hits.append((float(res[yy, xx]), x0 + xx + tw / 2, y0 + yy + th / 2))
            hits.sort(reverse=True)
            kept: list[tuple[float, float, float]] = []
            for score, x, y in hits:
                if all(abs(x - kx) > h or abs(y - ky) > h for _, kx, ky in kept):
                    kept.append((score, x, y))
            found += [(p, s, x, y, score) for score, x, y in kept]
    return found


def sign_marks(chart: Chart, bars: Bars) -> list[Mark]:
    """The best segno, and the coda signs: the last one starts the coda, earlier ones are To Coda."""
    marks = []
    segnos = [h for h in find_signs(chart, "segno") if h[4] >= SIGN_SCORE["segno"]]
    if segnos:
        p, s, x, _, score = max(segnos, key=lambda h: h[4])
        # The sign stands over the barline where the music to go back to begins.
        marks.append(Mark(SEGNO, bars.first[(p, s)] + _boundary(chart, p, s, x), value=round(score, 2), source="image"))
    codas = sorted(bars.first[(p, s)] + _bar_at(chart, p, s, x)
                   for p, s, x, _, score in find_signs(chart, "coda") if score >= SIGN_SCORE["coda"])
    for k, b in enumerate(codas):
        marks.append(Mark(CODA if k == len(codas) - 1 else TO_CODA, b, source="image"))
    return marks


# ---------------------------------------------------------------- marks from text


_PHRASES = [
    # D.S./D.C. as an instruction to jump, not mentioned in a sentence ("solo on D.S.").
    (re.compile(r"^(?:\W*)(?:D\.\s?S\.?|Dal\s+Segno)(?:\s*\S?\s*(?:al|à)\b.*)?\W*$", re.I), DS),
    (re.compile(r"^(?:\W*)(?:D\.\s?C\.?|Da\s+Capo)(?:\s*\S?\s*(?:al|à)\b.*)?\W*$", re.I), DC),
    (re.compile(r"\bTo\s*Coda", re.I), TO_CODA),
    (re.compile(r"(?<![a-z] )\bCoda\b", re.I), CODA),
    (re.compile(r"(?<!al )(?<!à )\bFine\b"), FINE),  # not "D.S. al Fine", which names it
    (re.compile(r"(?:play|repeat)?\s*(\d)\s*(?:x\b|X\b|×|times)", re.I), TIMES),
    (re.compile(r"\bfade", re.I), FADE),
]
SEGNO_GLYPHS = {"", "", "\U0001d10b"}
CODA_GLYPHS = {"", "", "\U0001d10c"}
_MUSIC = re.compile("[\ue000-\uf8ff\U0001d100-\U0001d1ff]")  # SMuFL's private use area, Unicode's music block


def _system_at(chart: Chart, p: int, y: float) -> int | None:
    """The system a line of text belongs to: the one it is in, else preferably the one below
    (marks are printed above the staff they apply to)."""
    best = None
    for s, sy in enumerate(chart.systems[p]):
        top, bot = sy.staves[0].top, sy.staves[-1].bot
        h = sy.staves[0].height
        d = 0 if top <= y <= bot else (top - y) if y < top else (y - bot) * 2.5
        if d < 4 * h and (best is None or d < best[0]):
            best = (d, s)
    return best[1] if best else None


def text_lines(page) -> list[tuple[str, tuple[float, float, float, float]]]:
    """The text of a PDF page as runs of words on one line, each with its box, in pixels
    at the layout's resolution. Words further apart than a few letters start a new run."""
    k = DPI / 72
    spans = []
    for block in page.get_text("dict")["blocks"]:
        for line in block.get("lines", []):
            for span in line["spans"]:
                # A music font's noteheads, rests and the like are not words; of its signs
                # only the segno and coda say where to go.
                text = "".join(c for c in span["text"] if not _MUSIC.match(c) or c in SEGNO_GLYPHS | CODA_GLYPHS).strip()
                if text:
                    x0, y0, x1, y1 = span["bbox"]
                    spans.append([text, x0 * k, y0 * k, x1 * k, y1 * k])
    spans.sort(key=lambda sp: (round((sp[2] + sp[4]) / 20), sp[1]))
    out: list[list] = []
    for sp in spans:
        last = out[-1] if out else None
        height = sp[4] - sp[2]
        if (last and abs((last[2] + last[4]) / 2 - (sp[2] + sp[4]) / 2) < height / 2
                and 0 <= sp[1] - last[3] < 1.5 * height):
            last[0] += " " + sp[0]
            last[3], last[2], last[4] = sp[3], min(last[2], sp[2]), max(last[4], sp[4])
        else:
            out.append(list(sp))
    return [(t, (x0, y0, x1, y1)) for t, x0, y0, x1, y1 in out]


_NOTE_NAME = re.compile(r"^[A-G][b#]?$")


def has_text(lines: list) -> bool:
    """Whether a page has a text layer beyond chart-labeler's own note names."""
    return sum(1 for text, _ in lines if not _NOTE_NAME.match(text)) >= 5


_ocr = None


_ocr_done: dict[int, tuple[Image.Image, list]] = {}


def ocr_lines(image: Image.Image) -> list[tuple[str, tuple[float, float, float, float]]]:
    """Text lines of a page image, by OCR (RapidOCR, which homr installs). Each image is read once."""
    done = _ocr_done.get(id(image))
    if done is not None and done[0] is image:
        return done[1]
    out = _ocr_read(image)
    _ocr_done[id(image)] = (image, out)
    return out


def _ocr_read(image: Image.Image) -> list[tuple[str, tuple[float, float, float, float]]]:
    global _ocr
    if _ocr is None:
        import contextlib
        import io

        from rapidocr import RapidOCR

        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            _ocr = RapidOCR()
        logging.getLogger("RapidOCR").setLevel(logging.WARNING)
    result = _ocr(np.asarray(image.convert("RGB")))
    if not result or result.boxes is None:
        return []
    out = []
    for box, text in zip(result.boxes, result.txts):
        xs, ys = [pt[0] for pt in box], [pt[1] for pt in box]
        out.append((str(text), (float(min(xs)), float(min(ys)), float(max(xs)), float(max(ys)))))
    return out


def page_text(chart: Chart, doc) -> dict[int, list]:
    """Text lines per page: OCR for scans (their text layer, if any, is often garbled),
    the text layer otherwise, OCR again where a page has none."""
    out = {}
    for n, page in enumerate(doc, start=1):
        lines = [] if chart.scan else text_lines(page)
        out[n] = lines if has_text(lines) else ocr_lines(chart.images[n])
    return out


def _letters(text: str) -> str:
    return re.sub(r"[^a-z]", "", text.lower())


def second_part(chart: Chart, lines_by_page: dict[int, list]) -> int | None:
    """The first page after the first page of music that repeats its title: a separate part
    or copy."""
    pages = [p for p in sorted(lines_by_page) if chart.systems.get(p)]
    if len(pages) < 2:
        return None

    def top_lines(p):
        height = chart.images[p].height if p in chart.images else 2200
        # A title is printed above the music, not sung in it.
        top = min(sy.staves[0].top for sy in chart.systems[p])
        return [(t, b) for t, b in lines_by_page[p] if b[3] < min(0.25 * height, top) and len(_letters(t)) >= 6]

    first = top_lines(pages[0])
    if not first:
        return None
    title = _letters(max(first, key=lambda tb: tb[1][3] - tb[1][1])[0])
    repeats = [p for p in pages[1:] if any(_letters(t) == title for t, _ in top_lines(p))]
    if len(repeats) > (len(pages) - 1) / 2:
        return None  # a running header on most pages
    return repeats[0] if repeats else None


def text_marks(chart: Chart, bars: Bars, lines_by_page: dict[int, list]) -> list[Mark]:
    marks = []
    for p, lines in lines_by_page.items():
        if p not in chart.systems:
            continue
        for text, (x0, y0, x1, y1) in lines:
            s = _system_at(chart, p, (y0 + y1) / 2)
            if s is None:
                continue
            base = bars.first[(p, s)]
            mid = (x0 + x1) / 2
            if set(text) & SEGNO_GLYPHS:
                marks.append(Mark(SEGNO, base + _boundary(chart, p, s, mid), source="text"))
            if set(text) & CODA_GLYPHS:
                # A coda sign at a system's start marks the coda; elsewhere it goes with "To Coda".
                b = _bar_at(chart, p, s, mid)
                kind = CODA if mid < chart.systems[p][s].x0 + 0.15 * (chart.systems[p][s].x1 - chart.systems[p][s].x0) else TO_CODA
                marks.append(Mark(kind, base + b, source="text"))
            for pattern, kind in _PHRASES:
                m = pattern.search(text)
                if not m:
                    continue
                if kind == CODA and (TO_CODA in [k for pt, k in _PHRASES if pt.search(text)] or re.search(r"al\s*Coda", text, re.I)):
                    continue
                # Jumps are printed at the end of the bar they leave, often running a little past
                # its barline; targets at the start of the bar they mark.
                if kind in (DS, DC, TO_CODA, FINE):
                    b = max(0, _boundary(chart, p, s, x1) - 1)
                else:
                    b = _bar_at(chart, p, s, x0 + 5)
                mark = Mark(kind, base + b, source="text")
                if kind == TIMES:
                    mark.value = int(m.group(1))
                    if not 2 <= mark.value <= 9:
                        continue
                if kind == FADE and re.search(r"ad\.?\s*lib", text, re.I):
                    mark.value = "ad lib"
                if kind in (DS, DC):
                    mark.value = "fine" if re.search(r"al\s*Fine", text, re.I) else "coda" if re.search(r"Coda", text, re.I) else None
                marks.append(mark)
    return marks


# ---------------------------------------------------------------- drafting


def staves_in_pixels(staves_by_page: dict[int, list]) -> dict[int, list]:
    """Copies of homr's staves with their coordinates turned from points into layout pixels."""
    k = DPI / 72
    out = {}
    for p, staves in staves_by_page.items():
        out[p] = []
        for st in staves:
            st = copy.copy(st)
            st.__dict__.pop("_model", None)  # fitted to the coordinates in points
            st.grid = [(x * k, [y * k for y in ys]) for x, ys in st.grid]
            st.tokens = [replace(t, xy=None if t.xy is None else (t.xy[0] * k, t.xy[1] * k)) for t in st.tokens]
            out[p].append(st)
    return out


def homr_layout(chart: Chart, staffs_by_page: dict[int, list], angles: dict[int, float]) -> list[str]:
    """Spec lines that group a scan's staves into systems the way homr did, for the pages where
    the detection on the page image came out differently.

    homr knows the kinds of staves, so a crooked or broken brace does not mislead it. It is
    only followed on a page where the detection left a staff on its own, and where each of
    homr's systems ends with a piano's lower staff: it can take two voices for a piano.
    """
    lines = []
    for p, staffs in staffs_by_page.items():
        if not any(len(sy.staves) == 1 for sy in chart.systems.get(p, [])):
            continue  # nothing was left over: the braces were found
        groups: list[list] = [[]]
        for st in staffs:
            groups[-1].append(st)
            if st.last_in_system:
                groups.append([])
        groups = [g for g in groups if g]
        if not groups or any(len(g) < 2 or not g[-1].is_lower_of_grand for g in groups):
            continue
        size, angle = chart.images[p].size, angles.get(p, 0.0)
        tops = []  # where homr's staves lie on the straightened page, with their system
        for s, g in enumerate(groups):
            for st in g:
                x = sum(st.x_range) / 2
                tops.append((turned(x, st.lines_at(x)[0], angle, size)[1], s))
        found = chart.staves[p]
        near = [next((i for i, t in enumerate(found) if abs(t.top - y) < 0.7 * t.height), None) for y, _ in tops]
        if [len(sy.staves) for sy in chart.systems[p]] == [len(g) for g in groups] and None not in near:
            continue
        missed = [round(y) for (y, _), i in zip(tops, near) if i is None]
        if missed:
            lines.append(f"addstaff p{p}: {' '.join(map(str, missed))}")
        staves = [(t.top, None) for i, t in enumerate(found) if i not in near]  # not a staff to homr
        staves = sorted(staves + [(found[i].top if i is not None else y, s) for (y, s), i in zip(tops, near)],
                        key=lambda t: t[0])
        sizes: list[int] = []
        last = None
        for _, s in staves:
            if s is None:
                sizes.append(0)
                last = None
            elif s == last:
                sizes[-1] += 1
            else:
                sizes.append(1)
                last = s
        if [n for n in sizes if n] == [len(g) for g in groups]:
            lines.append(f"group p{p}: {' '.join(map(str, sizes))}")
        elif missed:
            lines.pop()
    return lines


def turned(x: float, y: float, angle: float, size: tuple[int, int]) -> tuple[float, float]:
    """Where a point of a page lies after the page was straightened (layout.deskew)."""
    a = math.radians(angle)
    dx, dy = x - size[0] / 2, y - size[1] / 2
    return size[0] / 2 + dx * math.cos(a) + dy * math.sin(a), size[1] / 2 - dx * math.sin(a) + dy * math.cos(a)


def draft(chart: Chart, title: str, staffs_by_page: dict[int, list] | None = None,
          angles: dict[int, float] | None = None, lines_by_page: dict[int, list] | None = None,
          repeats_by_page: dict[int, list] | None = None) -> Draft:
    """A play-order spec for a chart, from homr's staves (pixels at DPI, before any deskew),
    the text lines of its pages and, for a PDF drawn with a music font, its repeat signs
    (chart_labeler.vector.repeat_signs)."""
    staffs_by_page, angles, lines_by_page = staffs_by_page or {}, angles or {}, lines_by_page or {}
    extra = []
    # Scans have no detected barlines: take homr's, and record them in the spec.
    for p, staffs in staffs_by_page.items():
        if p not in chart.systems:
            continue
        by_staff = _match_staves(chart, p, staffs, angles.get(p, 0.0))
        for s, sy in enumerate(chart.systems[p]):
            if sy.bars:
                continue
            read = [st for (ss, _), sts in by_staff.items() if ss == s for st in sts]
            xs = homr_bars(chart, p, s, read, angles.get(p, 0.0)) if read else []
            if xs:
                sy.bars = [(x - 2, x + 2) for x in xs]
                extra.append(f"bars p{p}s{s}: {' '.join(str(x) for x in xs)}")
    bars = Bars.of(chart)
    notes: list[str] = []
    n = len(bars)
    part = second_part(chart, lines_by_page)
    if part is not None:
        n = next((i for i, (p, _, _) in enumerate(bars.places) if p >= part), n)
        notes.append(f"page {part} repeats the title, so it is taken to be a separate part and left out")
    marks = (homr_marks(chart, bars, staffs_by_page, angles) + glyph_marks(chart, bars, repeats_by_page or {})
             + bracket_marks(chart, bars)
             + text_marks(chart, bars, lines_by_page))
    if any(m.kind in (DS, TO_CODA) for m in marks):  # signs only matter when something jumps to them
        marks += sign_marks(chart, bars)
    marks = _number_voltas([m for m in marks if m.bar < n])
    steps = play(n, marks, notes)
    return Draft(spec_text(title, steps, bars, chart, extra), marks, notes)
