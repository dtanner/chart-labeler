"""Chord names printed on a chart, and what they say about its bass line.

A piano left hand often plays a chord in another inversion than the chord name asks for: on
the 3rd or the 5th instead of the root. Played on bass, that can sound as if the song were in
another key. The chord names come from the PDF's text; a flat or sharp that the publisher drew
as a picture beside the letter (Musicnotes does) is told apart by its shape.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from fractions import Fraction

import numpy as np
import pymupdf

from chart_labeler.tab import ALTER, BEAT, OPEN, SEMITONES, Bar, Note, Tab, choose_frets

_ACC = {"b": "b", "♭": "b", "#": "#", "♯": "#"}
_NAME = re.compile(r"^(?P<root>[A-G][b#♭♯]?)(?P<kind>[^/\s]*)(?:/(?P<bass>[A-G][b#♭♯]?))?$")
_KIND = re.compile(r"^(?:m|mi|min|maj|ma|M|dim|aug|sus|add|o|°|ø|\+|-|\d|\(|\)|[b#♭♯](?=\d)|,|alt|no|omit)*$")
LOW = OPEN[0]  # chord bass notes are played from the low E up


@dataclass
class Chord:
    page: int  # from 1
    x: float  # left edge of the name, in points
    y: float  # its baseline
    name: str  # as printed, accidentals as b and #
    root: str
    bass: str  # the note after a slash, or the root

    @property
    def inverted(self) -> bool:
        """A slash chord whose bass is not its root, as A/E."""
        return self.bass != self.root


def parse(text: str) -> tuple[str, str] | None:
    """The root and the bass note of a chord name, or None if the text is not one."""
    text = text.strip().replace("♭", "b").replace("♯", "#")
    m = _NAME.match(text)
    if not m or not _KIND.match(m["kind"]):
        return None
    root = m["root"]
    return root, m["bass"] or root


def pitch_class(name: str) -> int:
    return (SEMITONES[name[0]] + ALTER[name[1:]]) % 12


@dataclass
class _Word:
    text: str
    x0: float
    y0: float
    x1: float
    y1: float


def _accidental(page: pymupdf.Page, box: pymupdf.Rect, letter: _Word) -> str:
    """Flat or sharp, from a small picture of one beside a letter: a flat's upper part is a
    single stem, a sharp has two stems and a bar across."""
    h = letter.y1 - letter.y0
    box = pymupdf.Rect(box.x0, max(box.y0, letter.y0 - 0.4 * h), box.x1, min(box.y1, letter.y1 + 0.3 * h))
    if box.is_empty:
        return ""
    pix = page.get_pixmap(clip=box, dpi=600, colorspace=pymupdf.csGRAY, alpha=False)
    ink = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width) < 128
    cols = ink.any(0)
    if not cols.any():
        return ""
    first = int(np.argmax(cols))
    gap = np.flatnonzero(~cols[first:])
    ink = ink[:, first : first + (int(gap[0]) if len(gap) else len(cols))]  # the sign, not the next letter
    rows = np.flatnonzero(ink.any(1))
    top = ink[rows[0] : rows[0] + max(1, (rows[-1] - rows[0]) * 3 // 10)]
    return "#" if top.any(0).sum() > 0.5 * ink.shape[1] else "b"


def _pictures(page: pymupdf.Page) -> list[pymupdf.Rect]:
    """Small pictures and drawings that may be accidentals of a chord name."""
    out = []
    for b in page.get_text("dict")["blocks"]:
        r = pymupdf.Rect(b["bbox"])
        if b["type"] == 1 and r.width < 8 and r.height < 32:
            out.append(r)
    for d in page.get_drawings():
        r = d["rect"]
        if 1 < r.width < 8 and 3 < r.height < 16:
            out.append(r)
    return out


def _words(page: pymupdf.Page) -> list[_Word]:
    """The page's words, with a letter, a drawn accidental and the rest of a chord name joined."""
    words = sorted((_Word(w[4], *w[:4]) for w in page.get_text("words")), key=lambda w: (round(w.y1), w.x0))
    pictures = None
    out: list[_Word] = []
    for w in words:
        last = out[-1] if out else None
        if last and abs(last.y1 - w.y1) < 1.5 and 0 <= w.x0 - last.x1 < 0.9 * (last.y1 - last.y0) \
                and re.fullmatch(r"[A-G]", last.text[-1:] if "/" in last.text else last.text) and parse(last.text):
            if pictures is None:
                pictures = _pictures(page)
            gap = pymupdf.Rect(last.x1 - 0.5, last.y0 - 0.4 * (last.y1 - last.y0), w.x0 + 0.5, last.y1 + 1)
            between = [r for r in pictures if gap.contains(r.tl) and r.x0 < w.x0]
            if between:
                sign = _accidental(page, between[0] | between[-1], last)
                if parse(last.text + sign + w.text) or parse(last.text + sign):
                    last.text += sign + w.text
                    last.x1, last.y0 = w.x1, min(last.y0, w.y0)
                    continue
        if last and abs(last.y1 - w.y1) < 1.5 and 0 <= w.x0 - last.x1 < 0.25 * (w.y1 - w.y0) \
                and parse(last.text + w.text) and not parse(w.text):
            last.text += w.text  # a chord name split into two words, as "C" "7sus"
            last.x1 = w.x1
            continue
        out.append(w)
    # A letter alone with a drawn accidental after it and nothing more: "B" then a flat.
    for w in out:
        if re.fullmatch(r"[A-G]", w.text) or re.fullmatch(r".*/[A-G]", w.text):
            if pictures is None:
                pictures = _pictures(page)
            h = w.y1 - w.y0
            after = [r for r in pictures if w.x1 - 0.5 <= r.x0 < w.x1 + 0.4 * h and w.y0 - 0.4 * h < r.y0 < w.y1]
            if after:
                sign = _accidental(page, after[0], w)
                if sign and parse(w.text + sign):
                    w.text += sign
                    w.x1 = after[0].x1
    return out


def read_chords(doc: pymupdf.Document) -> list[Chord]:
    """The chord names of a chart with a text layer, in reading order.

    A word counts when it reads as a chord name and most of the words in its line do too:
    lyrics and titles are lines of words, chord names stand in lines of their own.
    """
    chords: list[Chord] = []
    for number, page in enumerate(doc, start=1):
        words = _words(page)
        lines: list[list[_Word]] = []
        for w in sorted(words, key=lambda w: (w.y1, w.x0)):
            if lines and abs(lines[-1][0].y1 - w.y1) < 2:
                lines[-1].append(w)
            else:
                lines.append([w])
        for line in lines:
            named = [(w, parse(w.text)) for w in line]
            named = [(w, p) for w, p in named if p]
            if not named or 2 * len(named) <= len(line):
                continue
            for w, (root, bass) in named:
                name = w.text.replace("♭", "b").replace("♯", "#")
                chords.append(Chord(number, w.x0, w.y1, name, root, bass))
    return sorted(chords, key=lambda c: (c.page, c.y, c.x))


# ---------------------------------------------------------------- against the tab


@dataclass
class Line:
    """One line of the tab: its bars, the page, and the bass staff's bottom line in points."""
    page: int
    y: float
    bars: list[int]  # indexes into tab.bars
    starts: list[float]  # where each bar begins, in points
    ends: list[float]


def _lines(tab: Tab) -> list[Line]:
    lines: list[Line] = []
    for i, bar in enumerate(tab.bars):
        if bar.new_line or not lines:
            lines.append(Line(bar.page, 0.0, [], [], []))
        lines[-1].bars.append(i)
    for line in lines:
        ys = [n.y for i in line.bars for n in tab.bars[i].notes]
        line.y = float(np.median(ys)) if ys else 0.0
        xs = [n.x for i in line.bars for n in tab.bars[i].notes]
        left = min(xs, default=0.0) - 20
        for k, i in enumerate(line.bars):
            bar = tab.bars[i]
            line.starts.append(line.ends[-1] if line.ends else left)
            last = max((n.x for n in bar.notes), default=line.starts[-1])
            following = next((min(n.x for n in tab.bars[j].notes) for j in line.bars[k + 1:] if tab.bars[j].notes), None)
            end = bar.end_x or float("inf")
            if k == len(line.bars) - 1:
                end = float("inf")
            elif end <= last or (following is not None and end >= following):
                # The barline was read in the wrong place: it lies between the notes of the two bars.
                end = (last + following) / 2 if following is not None else float("inf")
            line.ends.append(end)
    return [line for line in lines if line.y]


def _own_line(chord: Chord, lines: list[Line]) -> Line | None:
    """The line a chord name is printed over: the first bass staff under it on its page."""
    below = [l for l in lines if l.page == chord.page and l.y > chord.y]
    return min(below, key=lambda l: l.y) if below else None


def place(tab: Tab, chords: list[Chord]) -> list[tuple[Chord, int, Fraction]]:
    """Each chord name with the bar it stands in (an index into tab.bars) and its onset there.

    The onset is that of the bass note printed under the name, or else worked out from where the
    name stands between the bar's notes, to the nearest beat."""
    lines = _lines(tab)
    gaps: dict[int, list[float]] = {}
    found = []
    for c in chords:
        line = _own_line(c, lines)
        if line is None:
            continue
        gaps.setdefault(line.page, []).append(line.y - c.y)
        found.append((c, line))
    usual = {p: float(np.median(g)) for p, g in gaps.items()}
    out = []
    for c, line in found:
        if line.y - c.y > 1.6 * usual[c.page]:
            continue  # far above its line: not a chord over the music
        at = c.x + 3  # the name starts at the left of the note it goes with
        k = next((k for k, (a, b) in enumerate(zip(line.starts, line.ends)) if a <= at < b), None)
        if k is None:
            continue
        i = line.bars[k]
        bar = tab.bars[i]
        out.append((c, i, _onset(bar, line.starts[k], line.ends[k], at)))
    return out


def _onset(bar: Bar, start: float, end: float, x: float) -> Fraction:
    full = bar.length or bar.expected
    near = [n for n in bar.notes if abs(n.x - x) < 8]
    if near:
        return min(near, key=lambda n: abs(n.x - x)).onset
    points = sorted({(start, 0.0)} | {(n.x, float(n.onset)) for n in bar.notes if n.timed}
                    | ({(end, float(full))} if end != float("inf") else set()))
    xs, ts = zip(*points)
    t = float(np.interp(x, xs, ts)) if len(points) > 1 else 0.0
    beat = BEAT if full >= BEAT else full
    onset = Fraction(round(t / float(beat))) * beat
    return min(max(onset, Fraction(0)), full - beat) if full > beat else Fraction(0)


@dataclass
class Off:
    chord: Chord
    bar: int  # numbered from 1
    note: Note


def inversions(tab: Tab, chords: list[Chord]) -> tuple[list[Off], int]:
    """The chord names under which the chart's bass note is not the chord's bass note (its root,
    or the note after the slash), and how many chord names have a bass note struck with them."""
    off, struck = [], 0
    for c, i, onset in place(tab, chords):
        note = next((n for n in tab.bars[i].notes if n.onset == onset and not n.held), None)
        if note is None:
            continue
        struck += 1
        if note.midi % 12 != pitch_class(c.bass):
            off.append(Off(c, i + 1, note))
    return off, struck


def chord_tab(tab: Tab, chords: list[Chord]) -> Tab:
    """A tab that plays the bass note of each chord name, where the name stands, and again at
    the start of each bar the chord goes on into. Its rhythm and lines are the chart's."""
    placed = place(tab, chords)
    by_bar: dict[int, list[tuple[Fraction, Chord]]] = {}
    for c, i, onset in placed:
        by_bar.setdefault(i, []).append((onset, c))
    lines = {i: line for line in _lines(tab) for i in line.bars}
    bars: list[Bar] = []
    now: Chord | None = None
    for i, old in enumerate(tab.bars):
        bar = Bar(length=old.length, expected=old.expected, beat_type=old.beat_type, repeat_start=old.repeat_start,
                  repeat_end=old.repeat_end, words=[w for w in old.words if w != "rhythm?"], new_line=old.new_line,
                  page=old.page, end_x=old.end_x)
        bars.append(bar)
        line = lines.get(i)
        if line is None or old.length is None:
            continue
        here = sorted({onset: c for onset, c in by_bar.get(i, [])}.items())
        if now is not None and (not here or here[0][0] > 0):
            here.insert(0, (Fraction(0), now))
        full = old.length or old.expected
        start = line.starts[line.bars.index(i)]
        for k, (onset, c) in enumerate(here):
            end = here[k + 1][0] if k + 1 < len(here) else full
            if end <= onset:
                continue
            x = c.x + 3 if onset or c is not now else next((n.x for n in old.notes), start + 10)
            pitch = LOW + (pitch_class(c.bass) - LOW) % 12
            bar.notes.append(Note(onset, end - onset, c.bass, pitch, True, page=line.page, x=x, y=line.y,
                                  head=line.y, sounding=pitch + 12))
            now = c
        if here:
            now = here[-1][1]
    printed = [n for b in bars for n in b.notes]
    return Tab(bars, choose_frets(printed), [], printed)


def simple_tab(tab: Tab, chords: list[Chord]) -> Tab:
    """The piano's bass line made simpler: the first note of each bar, and a note where the chord
    changes within the bar. Without chord names, a change is a new bass note half way through
    the bar. Each note is held until the next one."""
    changes: dict[int, set[Fraction]] = {}
    before: Chord | None = None
    for c, i, onset in place(tab, chords):
        if onset and (before is None or pitch_class(before.bass) != pitch_class(c.bass)):
            changes.setdefault(i, set()).add(onset)
        before = c
    bars: list[Bar] = []
    for i, old in enumerate(tab.bars):
        bar = replace(old, notes=[], words=list(old.words), used=set(old.used))
        bars.append(bar)
        if not old.notes:
            continue
        first = min(old.notes, key=lambda n: n.onset)
        full = old.length or old.expected
        if chords:
            wanted = changes.get(i, set())
        else:
            half = next((n for n in old.notes if n.onset == full / 2 and not n.held), None)
            wanted = {half.onset} if half and half.midi % 12 != first.midi % 12 else set()
        kept = [first] + [n for n in old.notes if n is not first and n.onset in wanted and not n.held]
        for k, n in enumerate(kept):
            end = kept[k + 1].onset if k + 1 < len(kept) else full
            bar.notes.append(replace(n, length=end - n.onset))
    # A note tied over from one the line now leaves out is plucked.
    last: Note | None = None
    for bar in bars:
        for n in bar.notes:
            n.held = n.held and last is not None and last.midi == n.midi
            last = n
    printed = [n for b in bars for n in b.notes]
    return Tab(bars, choose_frets(printed), [], printed)
