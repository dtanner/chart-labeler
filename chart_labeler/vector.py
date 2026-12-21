"""Exact note names for PDFs exported from notation software (MuseScore and others).

Such a PDF draws its music with a SMuFL music font: every notehead, clef and
accidental is a character whose code says what it is, placed exactly where it
is printed, and the staff lines and barlines are vector lines. Reading those
needs no recognition model, and nothing is guessed: the pitch follows from the
notehead's height on the staff, the clef, the key signature and the
accidentals earlier in the bar.

read_document returns None for a PDF this does not apply to (a scan, or a
music font without SMuFL codes), and the recognition models read it instead.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pymupdf

from chart_labeler.label import Label

# SMuFL code points.
NOTEHEADS = {0xE0A0: "breve", 0xE0A2: "whole", 0xE0A3: "half", 0xE0A4: "black"}
ACCIDENTALS = {0xE260: -1, 0xE261: 0, 0xE262: 1, 0xE263: 2, 0xE264: -2}
# Each clef's origin sits on its reference line: (letter, octave) of that line.
CLEFS = {
    0xE050: ("G", 4), 0xE051: ("G", 2), 0xE052: ("G", 3), 0xE053: ("G", 5), 0xE054: ("G", 6),
    0xE055: ("G", 3), 0xE056: ("G", 3), 0xE057: ("G", 3), 0xE07A: ("G", 4),
    0xE05C: ("C", 4), 0xE05D: ("C", 3), 0xE07B: ("C", 4),
    0xE062: ("F", 3), 0xE064: ("F", 1), 0xE065: ("F", 2), 0xE066: ("F", 4), 0xE067: ("F", 5), 0xE07C: ("F", 3),
}
BRACE = 0xE000
REPEAT_DOT = 0xE044
LETTERS = "CDEFGAB"
ALTER_TEXT = {-2: "bb", -1: "b", 0: "", 1: "#", 2: "x"}
CHORD = 1.6  # noteheads closer than this (staff spaces) are struck together
STACK = 0.9  # most an accidental stands from its chord, or from the next accidental of the chord
KEY_GAP = 2.5  # most a key signature stands from the clef or barline before it
SMALL = 0.85  # glyphs below this share of normal size are grace or cue notes


@dataclass
class Glyph:
    code: int
    x0: float
    x1: float
    y: float  # baseline: a notehead's or accidental's staff position, a clef's reference line
    size: float  # font size; a normal-size glyph's is one staff height

    @property
    def cx(self) -> float:
        return (self.x0 + self.x1) / 2


@dataclass
class Staff:
    lines: list[float]  # y of the five lines, top to bottom
    x0: float
    x1: float
    barlines: list[float] = field(default_factory=list)
    braced_below: bool = False  # the top staff of a brace (a piano's right hand)
    braced_above: bool = False

    @property
    def top(self) -> float:
        return self.lines[0]

    @property
    def bot(self) -> float:
        return self.lines[-1]

    @property
    def sp(self) -> float:
        return (self.bot - self.top) / 4

    def step(self, y: float) -> int:
        """Staff position: 0 on the bottom line, 1 in the space above it, -1 below it."""
        return round((self.bot - y) / (self.sp / 2))


def music_glyphs(page: pymupdf.Page) -> list[Glyph]:
    out = []
    for block in page.get_text("rawdict")["blocks"]:
        for line in block.get("lines", []):
            for span in line["spans"]:
                for c in span["chars"]:
                    code = ord(c["c"])
                    if 0xE000 <= code <= 0xF8FF:
                        out.append(Glyph(code, c["bbox"][0], c["bbox"][2], c["origin"][1], span["size"]))
    return out


def has_music_font(doc: pymupdf.Document) -> bool:
    """Whether the PDF's noteheads are SMuFL characters."""
    return any(g.code in NOTEHEADS for page in doc for g in music_glyphs(page))


def _lines(page: pymupdf.Page) -> tuple[list[tuple[float, float, float]], list[tuple[float, float, float]],
                                        list[pymupdf.Rect], list[pymupdf.Rect]]:
    """Horizontal segments (y, x0, x1), vertical segments (x, y0, y1), filled shapes and
    curves (ties, slurs)."""
    horizontal, vertical, filled, curves = [], [], [], []
    for d in page.get_drawings():
        if d["type"] != "s":
            filled.append(d["rect"])
            if any(item[0] == "c" for item in d["items"]):
                curves.append(d["rect"])
            continue
        for item in d["items"]:
            if item[0] != "l":
                continue
            a, b = item[1], item[2]
            if abs(a.y - b.y) < 0.2 and abs(a.x - b.x) > 0.5:
                horizontal.append(((a.y + b.y) / 2, min(a.x, b.x), max(a.x, b.x)))
            elif abs(a.x - b.x) < 0.2 and abs(a.y - b.y) > 0.5:
                vertical.append(((a.x + b.x) / 2, min(a.y, b.y), max(a.y, b.y)))
    return horizontal, vertical, filled, curves


def find_staves(horizontal: list[tuple[float, float, float]]) -> list[Staff]:
    """Five evenly spaced lines over the same stretch of the page make a staff.

    Staff lines are often drawn in pieces, one per bar; pieces on one height
    that touch are joined first.
    """
    joined: list[list[float]] = []
    for y, x0, x1 in sorted(horizontal, key=lambda h: (round(h[0], 1), h[1])):
        last = joined[-1] if joined else None
        if last and abs(last[0] - y) < 0.2 and x0 <= last[2] + 2:
            last[2] = max(last[2], x1)
        else:
            joined.append([y, x0, x1])
    long = [l for l in joined if l[2] - l[1] > 60]
    # Lines of one staff run over the same stretch of the page.
    runs: list[list[list[float]]] = []
    for line in sorted(long, key=lambda l: l[1]):
        run = next((r for r in runs if abs(r[0][1] - line[1]) <= 2 and abs(r[0][2] - line[2]) <= 2), None)
        if run is None:
            runs.append([line])
        else:
            run.append(line)
    staves = []
    for run in runs:
        run.sort(key=lambda l: l[0])
        i = 0
        while i + 5 <= len(run):
            ys = [l[0] for l in run[i : i + 5]]
            gaps = [b - a for a, b in zip(ys, ys[1:])]
            if min(gaps) > 1 and max(gaps) - min(gaps) < 0.1 * min(gaps) + 0.1:
                staves.append(Staff(ys, min(l[1] for l in run[i : i + 5]), max(l[2] for l in run[i : i + 5])))
                i += 5
            else:
                i += 1
    return sorted(staves, key=lambda s: (s.top, s.x0))


def _nearest_staff(staves: list[Staff], x: float, y: float) -> Staff | None:
    best = None
    for st in staves:
        if not st.x0 - 3 * st.sp <= x <= st.x1 + st.sp:
            continue
        d = max(st.top - y, y - st.bot, 0)
        if best is None or d < best[0]:
            best = (d, st)
    return best[1] if best else None


def _mark_braces(staves: list[Staff], glyphs: list[Glyph], filled: list[pymupdf.Rect]) -> None:
    """Pairs the staves a brace joins: a brace character, or a brace drawn as a shape.

    A brace character stands on the bottom line of its lower staff; it is
    stretched to its height, so its font size tells only roughly how tall it is.
    """
    def pair(lower: Staff) -> None:
        above = [st for st in staves if st.bot < lower.top and abs(st.x0 - lower.x0) < lower.sp]
        if above:
            upper = max(above, key=lambda st: st.top)
            upper.braced_below = True
            lower.braced_above = True

    for g in glyphs:
        if g.code != BRACE:
            continue
        lower = [st for st in staves if abs(st.bot - g.y) < st.sp and 0 <= st.x0 - g.x1 < 4 * st.sp]
        if lower:
            above = [st for st in staves if st.bot < lower[0].top and st.top >= g.y - 1.6 * g.size]
            if above:
                pair(lower[0])
    for r in filled:
        if r.height <= 3 * r.width or r.width <= 1:
            continue
        inside = [st for st in staves if 0 <= st.x0 - r.x1 < 4 * st.sp
                  and r.y0 - st.sp <= st.top and st.bot <= r.y1 + st.sp]
        if len(inside) == 2:
            pair(inside[1])


def _find_barlines(staves: list[Staff], vertical: list[tuple[float, float, float]],
                   heads: list[Glyph]) -> None:
    """Vertical lines that cross a whole staff and do not end at a notehead (a stem)."""
    for st in staves:
        sp = st.sp
        xs = []
        for x, y0, y1 in vertical:
            if not (st.x0 + sp < x <= st.x1 + 0.5 and y0 <= st.top + 0.3 * sp and y1 >= st.bot - 0.3 * sp):
                continue
            stem = any(min(abs(x - h.x0), abs(x - h.x1)) < 0.4 * sp
                       and min(abs(h.y - y0), abs(h.y - y1)) < 0.8 * sp for h in heads)
            if not stem:
                xs.append(x)
        st.barlines = sorted(xs)


def _columns(heads: list[Glyph], sp: float, direction=lambda g: None) -> list[list[Glyph]]:
    """Noteheads struck together: on one stem, pushed beside it by a second, or set a
    little apart by the other voice. The next beat stands further off.

    direction gives a head's stem direction ('up', 'down' or None).
    """
    stacks: list[list[Glyph]] = []  # heads one above another
    for h in sorted(heads, key=lambda g: g.x0):
        if stacks and h.x0 - stacks[-1][0].x0 < 0.5 * (h.x1 - h.x0):  # one stack, or voices nudged apart
            stacks[-1].append(h)
        else:
            stacks.append([h])
    out: list[list[Glyph]] = []
    for stack in stacks:
        if out:
            col = out[-1]
            width = stack[0].x1 - stack[0].x0
            dx = stack[0].x0 - min(g.x0 for g in col)
            # Two voices on one note with different heads (black and open) cannot share a
            # head: the second is set further right.
            unison = any(abs(g.y - h.y) < 0.25 * sp and g.code != h.code
                         and {direction(g), direction(h)} == {"up", "down"} for g in col for h in stack)
            if dx < CHORD * sp or (unison and dx < 2.5 * width):
                col.extend(stack)
                continue
        out.append(list(stack))
    return out


@dataclass
class _Clef:
    x: float
    x1: float
    letter: str
    octave: int
    step: int  # staff position of its reference line

    def diatonic(self, step: int) -> int:
        return self.octave * 7 + LETTERS.index(self.letter) + step - self.step


def _stem(h: Glyph, stems: list[tuple[float, float, float]], sp: float,
          heads: list[Glyph]) -> tuple[str, float, float] | None:
    """('up' or 'down', x, y of the free end) of the stem a notehead hangs on; None for
    none, or both.

    A stem's one end is at the outermost notehead of its chord and the other is
    free; heads of a chord between them have the stem running past them both ways.
    """
    def at_head(x: float, y: float) -> bool:
        return any(abs(g.y - y) < 0.7 * sp and min(abs(x - g.x0), abs(x - g.x1)) < 0.4 * sp for g in heads)

    up = down = None
    for x, y0, y1 in stems:
        if min(abs(x - h.x0), abs(x - h.x1)) < 0.4 * sp and y0 <= h.y + 0.7 * sp and y1 >= h.y - 0.7 * sp \
                and y1 - y0 > 1.5 * sp:
            top, bottom = at_head(x, y0), at_head(x, y1)
            if bottom and not top:
                up = (x, y0) if up is None or y0 < up[1] else up
            elif top and not bottom:
                down = (x, y1) if down is None or y1 > down[1] else down
    if up and not down:
        return "up", up[0], up[1]
    if down and not up:
        return "down", down[0], down[1]
    return None


HEAD_BEATS = {0xE0A0: 8.0, 0xE0A2: 4.0, 0xE0A3: 2.0, 0xE0A4: 1.0}
FLAG_BEATS = {0xE240: 0.5, 0xE241: 0.5, 0xE242: 0.25, 0xE243: 0.25, 0xE244: 0.125, 0xE245: 0.125,
              0xE246: 0.0625, 0xE247: 0.0625}
REST_BEATS = {0xE4E2: 8.0, 0xE4E3: 4.0, 0xE4E4: 2.0, 0xE4E5: 1.0, 0xE4E6: 0.5, 0xE4E7: 0.25, 0xE4E8: 0.125,
              0xE4E9: 0.0625}
DOT = 0xE1E7


class _Rhythm:
    """Rough note lengths in beats (quarter notes), from heads, flags, beams and dots.

    Tuplets are not read, so a triplet counts as longer than it is.
    """

    def __init__(self, st: Staff, glyphs: list[Glyph], stems, beams: list[pymupdf.Rect]):
        self.st, self.sp, self.stems, self.beams = st, st.sp, stems, beams
        self.flags = [g for g in glyphs if g.code in FLAG_BEATS]
        self.heads = [g for g in glyphs if g.code in NOTEHEADS]
        self.dots = [g for g in glyphs if g.code == DOT]

    def dotted(self, g: Glyph, beats: float) -> float:
        dots = [d for d in self.dots if 0 < d.x0 - g.x1 < 2.5 * self.sp and abs(d.y - g.y) < 0.6 * self.sp]
        return beats * (1.5 if dots else 1.0)

    def note(self, heads: list[Glyph]) -> float | None:
        """The length of a chord's notes on one stem."""
        h = heads[0]
        beats = HEAD_BEATS[h.code]
        if h.code == 0xE0A4:
            stem = next((s for g in heads if (s := _stem(g, self.stems, self.sp, self.heads))), None)
            if stem is None:
                return None
            _, x, tip = stem
            flag = [f for f in self.flags if abs(f.x0 - x) < 0.5 * self.sp and abs(f.y - tip) < 1.5 * self.sp]
            if flag:
                beats = FLAG_BEATS[flag[0].code]
            else:
                lo, hi = sorted((tip, tip + (2.5 if stem[0] == "up" else -2.5) * self.sp))
                n = sum(1 for b in self.beams if b.x0 - 0.2 <= x <= b.x1 + 0.2 and b.width > self.sp
                        and b.y0 <= hi and b.y1 >= lo)
                beats = 0.5 ** n
        return self.dotted(h, beats)

    def rest(self, g: Glyph) -> float:
        return self.dotted(g, REST_BEATS.get(g.code, 4.0))


def _covered(columns: list[list[Glyph]], st: Staff, glyphs: list[Glyph],
             stems: list[tuple[float, float, float]], beams: list[pymupdf.Rect]) -> set[int]:
    """Chords sounding over a held lower note of another voice.

    Two voices share the staff when stems point both ways: the lower voice's down,
    the upper's up. A chord of only up-stems that starts while a note of the lower
    voice is still held below it is not the bass. The hold ends after the held
    note's length, counted along the upper voice, at the lower voice's next note or
    rest, or at the barline. Where a length cannot be read the hold ends, so a bass
    note is never left out for want of reading.
    """
    sp = st.sp
    middle = (st.top + st.bot) / 2
    rhythm = _Rhythm(st, glyphs, stems, beams)
    rests = [g for g in glyphs if g.code in REST_BEATS]
    lower_rests = sorted(g.x0 for g in rests if g.y > middle + 0.75 * sp)
    out = set()
    held = None  # (y, x, beats left) of the held note
    bar = -1
    for i, col in enumerate(columns):
        x = min(g.x0 for g in col)
        b = sum(1 for bl in st.barlines if bl < x)
        if b != bar or (held and any(held[1] < r < x for r in lower_rests)):
            bar, held = b, None
        dirs = [("down", 0, 0) if g.code in (0xE0A0, 0xE0A2) else _stem(g, stems, sp, rhythm.heads) for g in col]
        ups = [g for g, d in zip(col, dirs) if d and d[0] == "up"]
        if len(ups) == len(col):
            if held is not None and held[2] > 1e-6 and max(g.y for g in col) < held[0] - 0.25 * sp:
                out.add(i)
            beats = rhythm.note(ups)
            if held is not None:
                upper_rests = sum(rhythm.rest(r) for r in rests if x < r.x0 and r.y <= middle + 0.75 * sp
                                  and (i + 1 == len(columns) or r.x0 < min(g.x0 for g in columns[i + 1])))
                left = held[2] - (beats if beats is not None else float("inf")) - upper_rests
                held = (held[0], held[1], left)
            continue
        lower = [g for g, d in zip(col, dirs) if not (d and d[0] == "up")]
        low = max(lower, key=lambda g: g.y)
        held = None
        if low is max(col, key=lambda g: g.y):
            length = rhythm.note([low])
            # The upper voice starts with it: a note on an up-stem, or a rest beside it.
            if ups:
                first = rhythm.note(ups)
            else:
                beside = [r for r in rests if abs(r.x0 - x) < 1.6 * sp and r.y <= middle + 0.75 * sp]
                first = rhythm.rest(beside[0]) if beside else None
                if first is not None:
                    following = [r for r in rests if x + 1.6 * sp <= r.x0 and r.y <= middle + 0.75 * sp
                                 and (i + 1 == len(columns) or r.x0 < min(g.x0 for g in columns[i + 1]))]
                    first += sum(rhythm.rest(r) for r in following)
            if length is not None and first is not None:
                held = (low.y, x, length - first)
    return out


def staff_labels(st: Staff, glyphs: list[Glyph], ties: list[pymupdf.Rect] | None = None,
                 carry: dict[int, int] | None = None, stems: list[tuple[float, float, float]] | None = None,
                 beams: list[pymupdf.Rect] | None = None, all_voices: bool = False) -> list[Label]:
    """The bass note of every chord on a staff, named.

    Unless all_voices is set, chords sounding over a held lower note are left out
    (see _covered); stems are the vertical lines near the staff, beams its filled shapes.

    ties are the curves near the staff. A note tied from the one before keeps its
    sharp or flat across the barline; carry holds those of notes tied over from the
    end of the staff before, and is filled with this staff's.
    """
    ties = ties or []
    carry = {} if carry is None else carry
    sp = st.sp
    normal = 4 * sp
    mine = [g for g in glyphs if g.size >= SMALL * normal]
    heads = [g for g in mine if g.code in NOTEHEADS]
    clefs = sorted((_Clef(g.x0, g.x1, *CLEFS[g.code], st.step(g.y)) for g in glyphs
                    if g.code in CLEFS and g.size >= 0.5 * normal), key=lambda c: c.x)
    if not heads or not clefs:
        return []

    def direction(g: Glyph) -> str | None:
        found = _stem(g, stems or [], sp, heads)
        return found[0] if found else None

    columns = _columns(heads, sp, direction)

    def clef_at(x: float) -> _Clef:
        current = clefs[0]
        for c in clefs:
            if c.x < x:
                current = c
        return current

    # A chord's accidentals stand close against it, in columns to its left; the
    # others are key signatures.
    attached: dict[tuple[int, int], int] = {}  # (column, step) -> alteration
    accidentals = [g for g in mine if g.code in ACCIDENTALS]
    taken: set[int] = set()
    for i, col in enumerate(columns):
        left, right = min(g.x0 for g in col), max(g.x0 for g in col)
        steps = {st.step(g.y) for g in col}
        edge = left
        while True:
            near = [k for k, a in enumerate(accidentals) if k not in taken and a.x0 < right
                    and edge - STACK * sp < a.x1 <= right + 0.3 * sp and st.step(a.y) in steps
                    and (i, st.step(a.y)) not in attached]
            if not near:
                break
            for k in near:
                a = accidentals[k]
                attached[(i, st.step(a.y))] = ACCIDENTALS[a.code]
                taken.add(k)
                edge = min(edge, a.x0)
    loose = sorted((a for k, a in enumerate(accidentals) if k not in taken), key=lambda g: g.x0)
    # Key signatures: runs of loose accidentals just after the start of the staff, a
    # barline or a clef. Each replaces the key from where it stands.
    starts = [st.x0] + st.barlines + [c.x1 for c in clefs]
    keys: list[tuple[float, dict[str, int]]] = [(float("-inf"), {})]
    run: list[Glyph] = []
    for a in loose + [None]:
        if a is not None and run and a.x0 - run[-1].x1 < 1.5 * sp:
            run.append(a)
            continue
        if run:
            after = max((x for x in starts if x < run[0].x0 + 0.5 * sp), default=None)
            if after is not None and run[0].x0 - after < KEY_GAP * sp:
                key = {}
                for k in run:
                    if ACCIDENTALS[k.code]:
                        key[LETTERS[clef_at(k.x0).diatonic(st.step(k.y)) % 7]] = ACCIDENTALS[k.code]
                keys.append((run[0].x0, key))
        run = [a] if a is not None else []

    def tie_into(col: list[Glyph], g: Glyph) -> pymupdf.Rect | None:
        x = min(h.x0 for h in col)
        return next((t for t in ties if x - 1.2 * sp <= t.x1 <= x + 0.5 * sp
                     and abs((t.y0 + t.y1) / 2 - g.y) < 1.2 * sp and t.width > sp), None)

    skip = set() if all_voices or not stems else _covered(columns, st, glyphs, stems, beams or [])
    labels = []
    bar, in_bar = -1, {}
    alters: list[dict[int, int]] = []  # per column: step -> alteration of its notes
    for i, col in enumerate(columns):
        x = min(g.x0 for g in col)
        b = sum(1 for bl in st.barlines if bl < x)
        if b != bar:
            bar, in_bar = b, {}
        key = next(k for kx, k in reversed(keys) if kx < x)
        clef = clef_at(x)
        here: dict[int, int] = {}
        for g in sorted(col, key=lambda g: g.y):
            step = st.step(g.y)
            d = clef.diatonic(step)
            if (i, step) in attached:  # an accidental holds for the rest of the bar
                in_bar[d] = here[step] = attached[(i, step)]
                continue
            here[step] = in_bar.get(d, key.get(LETTERS[d % 7], 0))
            tie = tie_into(col, g)
            if tie is None:
                continue
            start = next((j for j in range(i - 1, -1, -1) if step in alters[j]
                          and abs(max(h.x1 for h in columns[j]) - tie.x0) < 1.2 * sp), None)
            if start is not None:
                here[step] = alters[start][step]
            elif i == 0 and d in carry:  # tied over from the end of the staff before
                here[step] = carry[d]
        alters.append(here)
        if i in skip:
            continue
        low = max(col, key=lambda g: g.y)
        step = st.step(low.y)
        letter = LETTERS[clef.diatonic(step) % 7]
        labels.append(Label(text=letter + ALTER_TEXT[here[step]], x=low.cx, y=low.y, unit=sp, verified=True,
                            staff_bottom=st.bot, staff_top=st.top, step=step))
    carry.clear()
    if columns:  # notes tied over the end of the staff
        last = columns[-1]
        end = max(g.x1 for g in last)
        clef = clef_at(end)
        for g in last:
            if any(abs(t.x0 - end) < 1.2 * sp and t.x1 > end + sp and abs((t.y0 + t.y1) / 2 - g.y) < 1.2 * sp
                   for t in ties):
                carry[clef.diatonic(st.step(g.y))] = alters[-1][st.step(g.y)]
    return labels


def _is_bass(st: Staff, glyphs: list[Glyph]) -> bool:
    """The lower staff of a brace (a piano's left hand), or a staff that starts in bass clef."""
    if st.braced_below:
        return False
    if st.braced_above:
        return True
    clefs = sorted((g for g in glyphs if g.code in CLEFS), key=lambda g: g.x0)
    return bool(clefs) and CLEFS[clefs[0].code][0] == "F"


@dataclass
class Page:
    staves: list[Staff]
    glyphs: dict[int, list[Glyph]]  # per staff index
    curves: list[pymupdf.Rect] = field(default_factory=list)
    vertical: list[tuple[float, float, float]] = field(default_factory=list)
    filled: list[pymupdf.Rect] = field(default_factory=list)

    def beams(self, st: Staff) -> list[pymupdf.Rect]:
        return [r for r in self.filled if r.y1 > st.top - 8 * st.sp and r.y0 < st.bot + 8 * st.sp
                and r.x1 > st.x0 and r.x0 < st.x1]

    def stems(self, st: Staff) -> list[tuple[float, float, float]]:
        return [v for v in self.vertical if v[2] > st.top - 8 * st.sp and v[1] < st.bot + 8 * st.sp
                and st.x0 <= v[0] <= st.x1]

    def ties(self, st: Staff) -> list[pymupdf.Rect]:
        return [c for c in self.curves if st.top - 4 * st.sp < (c.y0 + c.y1) / 2 < st.bot + 4 * st.sp
                and c.height < 2 * st.sp]


def _rejoin_chords(staves: list[Staff], by_staff: dict[int, list[Glyph]],
                   vertical: list[tuple[float, float, float]]) -> None:
    """Gives the low notes of a chord back to its staff where they hang closer to the staff below.

    Notes between two staves go to the upper one when a stem joins them to its notes and to none
    on or under the lower staff's top line."""
    def on(stem, g: Glyph, sp: float) -> bool:
        x, y0, y1 = stem
        return min(abs(x - g.x0), abs(x - g.x1)) < 0.4 * sp and y0 - 0.7 * sp <= g.y <= y1 + 0.7 * sp

    for i, st in enumerate(staves):
        heads = [g for g in by_staff[i] if g.code in NOTEHEADS]
        for g in [g for g in heads if g.y < st.top - 0.75 * st.sp]:
            above = [k for k, o in enumerate(staves) if o.bot < g.y and o.x0 <= g.cx <= o.x1]
            if not above:
                continue
            k = max(above, key=lambda a: staves[a].bot)
            for stem in (v for v in vertical if v[2] - v[1] > 1.5 * st.sp and on(v, g, st.sp)):
                if (any(on(stem, h, st.sp) for h in by_staff[k] if h.code in NOTEHEADS)
                        and not any(on(stem, h, st.sp) for h in heads if h.y >= st.top - 0.75 * st.sp)):
                    by_staff[i].remove(g)
                    by_staff[k].append(g)
                    break


def read_page(page: pymupdf.Page) -> Page | None:
    glyphs = music_glyphs(page)
    if not any(g.code in NOTEHEADS for g in glyphs):
        return Page([], {})
    horizontal, vertical, filled, curves = _lines(page)
    staves = find_staves(horizontal)
    if not staves:
        return None
    by_staff: dict[int, list[Glyph]] = {i: [] for i in range(len(staves))}
    stray = 0
    for g in glyphs:
        st = _nearest_staff(staves, g.cx, g.y)
        if st is None:
            stray += g.code in NOTEHEADS
            continue
        if g.code in NOTEHEADS and max(st.top - g.y, g.y - st.bot) > 8 * st.sp:
            stray += 1
            continue
        by_staff[staves.index(st)].append(g)
    if stray > 2:
        return None  # noteheads off every staff found: the staves were not all found
    _rejoin_chords(staves, by_staff, vertical)
    _mark_braces(staves, glyphs, filled)
    heads = [g for g in glyphs if g.code in NOTEHEADS]
    _find_barlines(staves, vertical, heads)
    filled = [r for r in filled if r not in curves]
    return Page(staves, by_staff, curves, vertical, filled)


def read_document(doc: pymupdf.Document, all_voices: bool = False) -> list[list[Label]] | None:
    """Labels per page, or None when the PDF's music is not drawn with a SMuFL font, or
    its staves could not all be found."""
    if doc.is_encrypted or not has_music_font(doc) or any(p.rotation for p in doc):
        return None
    out = []
    carry: dict[int, int] = {}
    for page in doc:
        read = read_page(page)
        if read is None:
            return None
        labels = []
        for i, st in enumerate(read.staves):
            if _is_bass(st, read.glyphs[i]):
                labels += staff_labels(st, read.glyphs[i], read.ties(st), carry, read.stems(st),
                                       read.beams(st), all_voices)
        out.append(labels)
    return out


def repeat_signs(doc: pymupdf.Document) -> dict[int, list[tuple[str, float, float]]]:
    """Repeat barlines per page (numbered from 1): ('start' or 'end', x, y) in points, from the
    repeat dots beside a barline; dots right of it start a repeat, dots left of it end one.

    Empty for a PDF without a music font.
    """
    out: dict[int, list[tuple[str, float, float]]] = {}
    if not has_music_font(doc):
        return out
    for number, page in enumerate(doc, start=1):
        read = read_page(page)
        if read is None:
            continue
        found = []
        for i, st in enumerate(read.staves):
            dots = [g for g in read.glyphs[i] if g.code == REPEAT_DOT and st.top < g.y < st.bot]
            for x in sorted({round(d.cx) for d in dots}):
                bar = min(st.barlines + [st.x1], key=lambda b: abs(b - x), default=None)
                if bar is None or abs(bar - x) > 3 * st.sp:
                    continue
                kind = "start" if x > bar else "end"
                if not any(k == kind and abs(fx - x) < st.sp and abs(fy - (st.top + st.bot) / 2) < 1
                           for k, fx, fy in found):
                    found.append((kind, float(x), (st.top + st.bot) / 2))
        out[number] = found
    return out


def page_systems(page: pymupdf.Page) -> list[tuple[list[Staff], list[float]]] | None:
    """The page's systems as its drawing gives them: their staves, top to bottom, and the
    x of each barline (in points, the line that starts the system left out). None for a
    page not drawn with a music font, or whose staves were not all found.

    Staves belong to one system when a brace or a line at their left edge joins them. A
    barline counts when it crosses most staves of the system.
    """
    read = read_page(page)
    if read is None or not read.staves:
        return None
    staves = sorted(read.staves, key=lambda st: st.top)
    groups: list[list[Staff]] = []
    for st in staves:
        last = groups[-1][-1] if groups else None
        joined = last is not None and (
            (last.braced_below and st.braced_above)
            or any(abs(x - min(last.x0, st.x0)) < st.sp and y0 <= last.bot + 0.5 and y1 >= st.top - 0.5
                   for x, y0, y1 in read.vertical))
        if joined:
            groups[-1].append(st)
        else:
            groups.append([st])
    out = []
    for group in groups:
        sp = group[0].sp
        start = min(st.x0 for st in group)
        xs = sorted(x for st in group for x in st.barlines if x > start + sp)
        bars: list[list[float]] = []  # barlines of the staves, one cluster per barline
        for x in xs:
            if bars and x - bars[-1][-1] < 0.5:
                bars[-1].append(x)
            else:
                bars.append([x])
        out.append((group, [sum(b) / len(b) for b in bars if 2 * len(b) >= len(group)]))
    return out
