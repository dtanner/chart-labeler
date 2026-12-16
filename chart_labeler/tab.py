"""Writes the bass line of a chart as tablature, in a MusicXML file.

The notes are the ones the labelled chart shows. Their octave and their length come from
the recognition model's readings of the page, of which the one whose bar adds up to the
time signature is used, bar by bar. Every line of the chart becomes one line of the tab,
so that the two can be compared side by side. What could not be settled is written on the tab: a bar
that does not add up says "rhythm?", and a note the chart has but the tab lacks is named.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from collections import Counter
from dataclasses import dataclass, field
from fractions import Fraction
from math import lcm

from chart_labeler.label import CLEF_BOTTOM_LINE, LETTERS, Label, chords, labels_for_staff, may_get_labels
from chart_labeler.omr import StaffRead, Token

OPEN = (28, 33, 38, 43)  # the sounding pitch of the open strings, E A D G (MIDI)
TUNING = ("E1", "A1", "D2", "G2")
FRETS = 20
SPAN = 4  # frets the hand covers without moving
OCTAVE_UP = 0.8  # cost of a note in another octave than a bass reads it, in frets of hand movement
OCTAVE_CHANGE = 2.5  # cost of changing the octave between two notes
LEAP_LOST = 12.0  # cost of playing an octave leap of the chart as the same note twice, or a
# repeated note of the chart in two octaves
SEMITONES = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
ALTER = {"": 0, "b": -1, "#": 1, "bb": -2, "x": 2}
TYPES = {Fraction(2): "breve", Fraction(1): "whole", Fraction(1, 2): "half", Fraction(1, 4): "quarter",
         Fraction(1, 8): "eighth", Fraction(1, 16): "16th", Fraction(1, 32): "32nd", Fraction(1, 64): "64th",
         Fraction(1, 128): "128th"}
BEAT = Fraction(1, 4)
UNSURE = "#E06C00"


@dataclass
class Note:
    onset: Fraction  # from the start of the bar, in whole notes
    length: Fraction
    name: str  # as labelled on the chart, e.g. "Bb"
    midi: int  # the pitch to play; first as a bass reads the note, then in the octave that fits
    sure: bool
    starts_slur: bool = False
    ends_slur: bool = False
    held: bool = False  # tied to the note before: it is not plucked again
    string: int = 0  # 0 is the low E
    fret: int = 0
    sounding: int = 0  # the pitch the chart's own instrument plays
    page: int = 0  # where it is printed: the notehead's x and the staff's bottom line, in points
    x: float = 0.0
    y: float = 0.0
    head: float = 0.0  # the notehead's y
    timed: bool = True  # its onset and length are to be trusted


@dataclass
class Bar:
    notes: list[Note] = field(default_factory=list)
    length: Fraction | None = None  # None: nothing but a whole-bar rest
    expected: Fraction = Fraction(1)  # what the time signature asks for
    beat_type: int | None = None  # the bottom of a time signature printed at this bar
    repeat_start: bool = False
    repeat_end: bool = False
    words: list[str] = field(default_factory=list)
    new_line: bool = False
    page: int = 0
    end_x: float | None = None  # roughly where its closing barline is
    used: set[int] = field(default_factory=set)  # which of the line's labels its notes are


@dataclass
class Tab:
    bars: list[Bar]
    raised: int = 0  # notes in a higher octave than a bass would read them
    missing: list[Note] = field(default_factory=list)  # notes of the chart without a place in the rhythm
    printed: list[Note] = field(default_factory=list)  # all notes, those too, in the order they are printed

    @property
    def notes(self) -> list[Note]:
        return [n for b in self.bars for n in b.notes]

    @property
    def doubtful(self) -> list[int]:
        """The numbers of the bars whose rhythm does not add up."""
        return [i for i, b in enumerate(self.bars, start=1) if "rhythm?" in b.words]


# ---------------------------------------------------------------- reading the rhythm


def _exact(length: float) -> Fraction:
    return Fraction(length).limit_denominator(960)


def _lower(staff: StaffRead, t: Token) -> bool:
    return not staff.is_lower_of_grand or t.position.startswith("lower")


def _bars(staff: StaffRead, labels: list[tuple[int, Label, Label]], own: bool) -> list[Bar]:
    """The bars of one staff from one reading, with the notes that are in `labels`: (index,
    this reading's label, the label on the chart).

    With `own`, time is counted on the bass staff alone; otherwise on both hands together,
    which fills in what the model left out of one of them.
    """
    by_token = {id(mine.token): (i, mine, final) for i, mine, final in labels}
    bars: list[Bar] = []
    groups: list[list[Token]] = []
    beat_type = None
    repeat_start = False

    def close(end_x: float | None) -> None:
        nonlocal groups, beat_type, repeat_start
        timed = [[t for t in g if t.duration > 0 and (_lower(staff, t) or not own)] for g in groups]
        timed = [g for g in timed if g]
        groups = []
        if not timed:
            return
        voices = Counter(t.position for g in timed for t in g)
        resting = [t for g in timed for t in g if t.rhythm.startswith("rest_") and t.rhythm.endswith("m")]
        bar = Bar(beat_type=beat_type, repeat_start=repeat_start, end_x=end_x)
        beat_type, repeat_start = None, False
        bars.append(bar)
        if resting:
            bars.extend(Bar() for _ in range(int(resting[0].rhythm[5:-1]) - 1))
            return
        now, free_at = Fraction(0), {}
        for g in timed:
            # A whole rest alone in its voice fills the bar, however long that is.
            g = [t for t in g if not (t.rhythm == "rest_1" and voices[t.position] == 1)]
            if not g:
                continue
            for t in g:
                free_at[t.position] = now + _exact(t.duration)
                if id(t) in by_token:
                    i, mine, final = by_token[id(t)]
                    written = _written(mine.pitch, final.text)
                    # A tie is often marked on another note of the chord than the lowest.
                    slurs = [o.slur for o in g if _lower(staff, o) and o.rhythm.startswith("note")]
                    # A bass sounds an octave below what is written, a piano does not.
                    sounding = written if staff.is_lower_of_grand else written - 12
                    bar.notes.append(Note(now, _exact(t.duration), final.text, written - 12, final.verified,
                                          any("slurStart" in s for s in slurs), any("slurStop" in s for s in slurs),
                                          sounding=sounding, x=final.x, y=final.staff_bottom,
                                          head=final.y))
                    bar.used.add(i)
            now = min((end for end in free_at.values() if end > now), default=now)
        bar.length = max(free_at.values(), default=None)

    for group in chords(staff.tokens):
        first = group[0].rhythm
        signs = [t.rhythm for t in group]
        if any("barline" in s or s.startswith("repeat") for s in signs):
            end_x = next((t.xy[0] for t in group if t.xy), None)
            close(end_x)
            if bars and any(s in ("repeatEnd", "repeatEndStart") for s in signs):
                bars[-1].repeat_end = True
            repeat_start = repeat_start or any(s in ("repeatStart", "repeatEndStart") for s in signs)
        elif first.startswith("timeSignature"):
            beat_type = int(first.split("/")[1])
        else:
            groups.append(group)
    close(None)
    return bars


def _written(pitch: str, name: str) -> int:
    """The written pitch of a note that one reading has as `pitch` and the chart as `name`.

    They differ when the reading missed a change of clef; the same place on the staff is
    twelve steps higher in the treble clef than in the bass clef.
    """
    step = 7 * int(pitch[1:]) + LETTERS.index(pitch[0])
    off = (LETTERS.index(name[0]) - step) % 7
    step += {5: 12, 2: -12}.get(off, off if off < 4 else off - 7)
    octave, letter = divmod(step, 7)
    return 12 * (octave + 1) + SEMITONES[LETTERS[letter]] + ALTER[name[1:]]


def _pair(mine: list[Label], chart: list[Label]) -> list[tuple[int, Label, Label]]:
    """Which label of the chart each label of one reading became."""
    near = sorted((abs(a.x - b.x), i, j) for i, a in enumerate(mine) for j, b in enumerate(chart)
                  if a.step == b.step and abs(a.x - b.x) < 1.5 * b.unit)
    pairs, taken_i, taken_j = [], set(), set()
    for _, i, j in near:
        if i not in taken_i and j not in taken_j:
            taken_i.add(i)
            taken_j.add(j)
            pairs.append((j, mine[i], chart[j]))
    return pairs


def _height(staff: StaffRead) -> tuple[float, float]:
    x = sum(staff.x_range) / 2
    return staff.lines_at(x)[4], staff.unit_at(x)


def _bass_lines(readings: list[list[StaffRead]]) -> list[list[StaffRead]]:
    """The bass staves of a page, top to bottom, each as the readings that found it."""
    lines: list[list[StaffRead]] = []
    for staffs in readings:
        for staff in staffs:
            if not may_get_labels(staff):
                continue
            bottom, unit = _height(staff)
            line = next((l for l in lines if abs(_height(l[0])[0] - bottom) < 3 * unit), None)
            if line is None:
                lines.append([staff])
            else:
                line.append(staff)
    lines = [l for l in lines if 2 * len(l) > len(readings)]
    return sorted(lines, key=lambda l: _height(l[0])[0])


def _usual(lengths: list[Fraction], before: Fraction) -> Fraction:
    counts = Counter(lengths)
    return max(counts, key=lambda c: (counts[c], c == before), default=before)


def read_tab(labels: list[list[Label]], readings: list[list[list[StaffRead]]]) -> Tab:
    """The tab of a chart from its labels per page and the staves of every reading (reading ->
    page -> staves)."""
    # page, staff line distance, the line's labels, versions
    lines: list[tuple[int, float, list[Label], list[list[Bar]]]] = []
    missing: list[Note] = []
    for p, page_labels in enumerate(labels):
        rest = list(page_labels)
        for found in _bass_lines([run[p] for run in readings]):
            bottom, unit = _height(found[0])
            chart = [l for l in rest if abs(l.staff_bottom - bottom) < 3 * unit]
            rest = [l for l in rest if not any(l is c for c in chart)]
            chart = [l for l in chart if not _doubled(l, chart)]
            versions = []
            for staff in found:
                pairs = _pair(labels_for_staff(staff, True).labels, chart)
                versions += [_bars(staff, pairs, own) for own in (False, True)]
            lines.append((p + 1, unit, chart, versions))
        missing += [_untimed(l, p + 1) for l in rest]

    # The time signature is printed without its top number in the model's reading, so a
    # bar's right length is the one most bars have until the next signature.
    changes = [0] + [n for n, (*_, versions) in enumerate(lines)
                     if n and 2 * sum(any(b.beat_type for b in v) for v in versions) > len(versions)]
    bars: list[Bar] = []
    full = Fraction(1)
    for start, end in zip(changes, changes[1:] + [len(lines)]):
        full = _usual([b.length for *_, versions in lines[start:end] for v in versions for b in v if b.length], full)
        for page, unit, chart, versions in lines[start:end]:
            def fits(b: Bar) -> bool:
                return b.length in (None, full)

            base = max(versions, key=lambda v: (sum(len(b.used) for b in v), sum(map(fits, v)), -len(v)), default=[])
            alike = [v for v in versions if len(v) == len(base)]
            line = [max((v[i] for v in alike), key=lambda b: (len(b.used), fits(b), b is base[i]))
                    for i in range(len(base))]
            for bar, original in zip(line, base):
                bar.repeat_start, bar.repeat_end = original.repeat_start, original.repeat_end
                bar.beat_type, bar.page, bar.end_x = original.beat_type, page, original.end_x
            if line:
                line[0].new_line = True
            used = set().union(*(b.used for b in line))
            for i, label in enumerate(chart):
                if i not in used:
                    missing.append(_untimed(label, page))
                    home = next((b for b in line if b.end_x and label.x < b.end_x), line[-1] if line else None)
                    if home:
                        home.words.append(f"missing: {label.text}")
            for bar in line:
                _settle(bar, full)
                for note in bar.notes:
                    note.page = page
            for before, bar in zip(line, line[1:]):
                # A note whose head was not found can have a place in the bar before its own.
                for note in bar.notes:
                    if before.end_x and note.x < before.end_x - 2 * unit:
                        note.x = before.end_x + 3 * unit
            bars += line
    _follow_signatures(bars)
    _check_lengths(bars)
    _join_held(bars)
    for bar in bars:
        for note in bar.notes:
            note.timed = "rhythm?" not in bar.words
    printed = _in_order([n for b in bars for n in b.notes], missing)
    return Tab(bars, choose_frets(printed), missing, printed)


def _doubled(label: Label, chart: list[Label]) -> bool:
    """An uncertain label that repeats the one beside it: the same note, read in two places."""
    return not label.verified and any(o is not label and o.step == label.step and o.text == label.text
                                      and abs(o.x - label.x) < 2.6 * label.unit for o in chart)


def _untimed(label: Label, page: int) -> Note:
    """A note known only from its label on the chart, taken to be in the bass clef."""
    octave, letter = divmod(label.step + CLEF_BOTTOM_LINE["clef_F4"], 7)
    wanted = LETTERS.index(label.text[0])
    octave += round((letter - wanted) / 7)  # another clef: the nearest note of that name
    midi = 12 * (octave + 1) + SEMITONES[label.text[0]] + ALTER[label.text[1:]]
    return Note(Fraction(0), Fraction(0), label.text, midi - 12, label.verified, sounding=midi,
                page=page, x=label.x, y=label.staff_bottom, head=label.y, timed=False)


def _in_order(notes: list[Note], missing: list[Note]) -> list[Note]:
    """Puts the missing notes among the others, by where they are printed."""
    out = list(notes)
    for m in missing:
        after = [i for i, n in enumerate(out) if (n.page, n.y) < (m.page, m.y - 20)
                 or (n.page == m.page and abs(n.y - m.y) <= 20 and n.x < m.x)]
        out.insert(after[-1] + 1 if after else 0, m)
    return out


def _settle(bar: Bar, full: Fraction) -> None:
    """One note at a time: each ends where the next begins."""
    bar.expected = full
    lowest: dict[Fraction, Note] = {}
    for n in bar.notes:
        if n.onset not in lowest or n.midi < lowest[n.onset].midi:
            lowest[n.onset] = n
    bar.notes = [lowest[k] for k in sorted(lowest)]
    for a, b in zip(bar.notes, bar.notes[1:]):
        a.length = min(a.length, b.onset - a.onset)
    bar.length = bar.length or full


def _follow_signatures(bars: list[Bar]) -> None:
    """A time signature printed for a few bars only, such as one bar of 2/4."""
    printed = [i for i, b in enumerate(bars) if b.beat_type]
    for start, end in zip(printed, printed[1:] + [len(bars)]):
        length = bars[start].length
        if length != bars[start].expected and _usual([b.length for b in bars[start:end]], length) == length:
            for bar in bars[start:end]:
                bar.expected = length


def _check_lengths(bars: list[Bar]) -> None:
    """Marks the bars that do not add up. An upbeat is short, and so may be the bar that makes
    up for it, or the two halves of a bar with a repeat sign or the end of a line inside it."""
    for i, bar in enumerate(bars):
        full = bar.expected
        if bar.length == full or (i == 0 and bar.length < full):
            continue
        beside = bars[max(i - 1, 0):i] + bars[i + 1:i + 2]
        if any(b.length + bar.length == full for b in beside):
            continue
        if i == len(bars) - 1 and bars[0].length + bar.length == full:
            continue
        bar.words.append("rhythm?")


def _join_held(bars: list[Bar]) -> None:
    before: tuple[Bar, Note] | None = None
    for i, bar in enumerate(bars):
        for note in bar.notes:
            if before is not None:
                home, last = before
                touching = (last.onset + last.length == note.onset if home is bar else
                            i and home is bars[i - 1] and note.onset == 0 and last.onset + last.length == home.length)
                note.held = bool(touching and last.midi == note.midi and last.starts_slur and note.ends_slur)
            before = bar, note


# ---------------------------------------------------------------- strings and frets


def _changed(written: int | None, octaves: int) -> bool:
    """Whether moving `octaves` between two notes `written` apart flattens an octave leap
    into a repeated note, or turns a repeated note into an octave leap."""
    if written is None or not octaves:
        return False
    return written == 0 or written + 12 * octaves == 0


def choose_frets(notes: list[Note]) -> int:
    """Picks the octave, string and fret of every note, and returns how many notes are in a
    higher octave than a bass would read them.

    It takes the way through the notes that moves the hand least, low on the neck where it can.
    Notes below the low E have to go up an octave. The notes around them go along when that
    keeps a run together, or keeps an octave leap from the low note a leap, but not for long.
    """
    if not notes:
        return 0
    # (hand position, octaves up) -> cost, string
    paths: dict[tuple[int, int], tuple[float, int]] = {(1, 0): (0.0, 0)}
    steps: list[dict] = []
    before: int | None = None  # the pitch of the note before, as a bass reads it
    for n in notes:
        written = None if before is None else n.midi - before
        options: dict[tuple[int, int], tuple] = {}  # state -> cost, string, fret, state before
        octaves = [-1, 0, 1, 2]
        if n.midi - 12 > OPEN[-1] + FRETS:  # a treble clef passage above the neck comes down further
            octaves = [(OPEN[-1] + FRETS - n.midi) // 12]
        for up in octaves:
            for string, tone in enumerate(OPEN):
                fret = n.midi + 12 * up - tone
                if not 0 <= fret <= FRETS:
                    continue
                for state, (cost, last_string) in paths.items():
                    hand, last_up = state
                    for new in [hand] if fret == 0 else range(max(fret - SPAN + 1, 1), fret + 1):
                        total = (cost + abs(new - hand) + 0.12 * new + 0.02 * (fret - new) * (fret > 0)
                                 + 0.1 * abs(string - last_string) + OCTAVE_UP * abs(up)
                                 + OCTAVE_CHANGE * abs(up - last_up)
                                 + LEAP_LOST * _changed(written, up - last_up))
                        if (new, up) not in options or total < options[new, up][0]:
                            options[new, up] = (total, string, fret, state)
        steps.append(options)
        before = n.midi
        paths = {state: (o[0], o[1]) for state, o in options.items()}
    state = min(paths, key=lambda s: paths[s][0])
    raised = 0
    for n, options in zip(reversed(notes), reversed(steps)):
        raised += state[1] > 0
        n.midi += 12 * state[1]
        _, n.string, n.fret, state = options[state]
    return raised


# ---------------------------------------------------------------- MusicXML


def symbol(length: Fraction) -> tuple[str, int, int, int] | None:
    """Note type, dots and tuplet (3 in the time of 2) for a length one symbol can show."""
    odd = length.denominator
    while odd % 2 == 0:
        odd //= 2
    normal = 1 << (odd.bit_length() - 1)
    written = length * odd / normal
    for dots, factor in enumerate((Fraction(1), Fraction(3, 2), Fraction(7, 4))):
        if written / factor in TYPES:
            return TYPES[written / factor], dots, odd, normal
    return None


def _is_tuplet(time: Fraction) -> bool:
    return bool(time.denominator & (time.denominator - 1))


def split(start: Fraction, end: Fraction) -> list[Fraction]:
    """Lengths that a single symbol can show and that together fill start to end."""
    if end <= start:
        return []
    if symbol(end - start):
        return [end - start]
    if _is_tuplet(start) or _is_tuplet(end):
        # Keep a tuplet within its beat.
        cut = (start // BEAT + 1) * BEAT if _is_tuplet(start) else (end // BEAT) * BEAT
        if start < cut < end:
            return split(start, cut) + split(cut, end)
        step = Fraction(1, max(start.denominator, end.denominator))
        size = max((t for k in range(1, int((end - start) / step) + 1)
                    if symbol(t := k * step)), default=end - start)
        return [size] + (split(start + size, end) if size < end - start else [])
    size = max((t for t in TYPES if t <= end - start), default=end - start)
    return [size] + split(start + size, end)


def _sub(parent: ET.Element, tag: str, text=None, **attributes) -> ET.Element:
    e = ET.SubElement(parent, tag, {k.replace("_", "-"): str(v) for k, v in attributes.items()})
    if text is not None:
        e.text = str(text)
    return e


def to_musicxml(tab: Tab, title: str) -> bytes:
    divisions = 1  # per quarter note
    for bar in tab.bars:
        for time in [bar.length] + [t for n in bar.notes for t in (n.onset, n.length)]:
            divisions = lcm(divisions, (time * 4).denominator)
    divisions *= 16

    root = ET.Element("score-partwise", version="4.0")
    _sub(_sub(root, "work"), "work-title", title)
    part_info = _sub(_sub(root, "part-list"), "score-part", id="P1")
    _sub(part_info, "part-name", "Bass")
    instrument = _sub(part_info, "score-instrument", id="P1-I1")
    _sub(instrument, "instrument-name", "Electric Bass")
    _sub(instrument, "instrument-sound", "pluck.bass.electric")
    midi = _sub(part_info, "midi-instrument", id="P1-I1")
    _sub(midi, "midi-channel", 1)
    _sub(midi, "midi-program", 34)
    part = _sub(root, "part", id="P1")

    notes = tab.notes
    held_after = {id(a): b.held for a, b in zip(notes, notes[1:])}
    shown = None
    beat_type = 4
    for number, bar in enumerate(tab.bars, start=1):
        measure = _sub(part, "measure", number=number)
        if bar.new_line and number > 1:
            _sub(measure, "print", new_system="yes")
        beat_type = bar.beat_type or beat_type
        while (bar.expected * beat_type).denominator != 1:
            beat_type *= 2
        time = (int(bar.expected * beat_type), beat_type)
        if number == 1 or time != shown:
            attributes = _sub(measure, "attributes")
            if number == 1:
                _sub(attributes, "divisions", divisions)
                _sub(_sub(attributes, "key"), "fifths", 0)
            e = _sub(attributes, "time")
            _sub(e, "beats", time[0])
            _sub(e, "beat-type", time[1])
            if number == 1:
                clef = _sub(attributes, "clef")
                _sub(clef, "sign", "TAB")
                _sub(clef, "line", 4)
                details = _sub(attributes, "staff-details")
                _sub(details, "staff-lines", len(OPEN))
                for line, pitch in enumerate(TUNING, start=1):
                    tuning = _sub(details, "staff-tuning", line=line)
                    _sub(tuning, "tuning-step", pitch[0])
                    _sub(tuning, "tuning-octave", pitch[1])
            shown = time
        if bar.length != bar.expected:
            measure.set("implicit", "yes")
        if bar.repeat_start:
            barline = _sub(measure, "barline", location="left")
            _sub(barline, "bar-style", "heavy-light")
            _sub(barline, "repeat", direction="forward")
        if bar.words:
            direction = _sub(measure, "direction", placement="above")
            _sub(_sub(direction, "direction-type"), "words", ", ".join(bar.words), color=UNSURE)
        _write_notes(measure, bar, divisions, held_after)
        if bar.repeat_end:
            barline = _sub(measure, "barline", location="right")
            _sub(barline, "bar-style", "light-heavy")
            _sub(barline, "repeat", direction="backward")
    ET.indent(root)
    return (b'<?xml version="1.0" encoding="UTF-8"?>\n<!DOCTYPE score-partwise PUBLIC "-//Recordare//DTD '
            b'MusicXML 4.0 Partwise//EN" "http://www.musicxml.org/dtds/partwise.dtd">\n' + ET.tostring(root))


def _write_notes(measure: ET.Element, bar: Bar, divisions: int, held_after: dict[int, bool]) -> None:
    if not bar.notes:
        e = _sub(measure, "note")
        _sub(e, "rest", measure="yes")
        _sub(e, "duration", int(bar.length * 4 * divisions))
        _sub(e, "voice", 1)
        return
    pieces: list[tuple[Fraction, Note | None, bool, bool]] = []  # length, note, first, last
    now = Fraction(0)
    for n in bar.notes:
        pieces += [(size, None, True, True) for size in split(now, n.onset)]
        sizes = split(n.onset, n.onset + n.length)
        pieces += [(size, n, i == 0, i == len(sizes) - 1) for i, size in enumerate(sizes)]
        now = n.onset + n.length
    pieces += [(size, None, True, True) for size in split(now, bar.length)]

    open_at: Fraction | None = None  # where the current tuplet began
    now = Fraction(0)
    for size, n, first, last in pieces:
        e = _sub(measure, "note")
        if n is None:
            _sub(e, "rest")
        else:
            if not n.sure:
                e.set("color", UNSURE)
            pitch = _sub(e, "pitch")
            alter = ALTER[n.name[1:]]
            _sub(pitch, "step", n.name[0])
            if alter:
                _sub(pitch, "alter", alter)
            _sub(pitch, "octave", (n.midi - alter) // 12 - 1)
        _sub(e, "duration", int(size * 4 * divisions))
        from_before = n is not None and (not first or n.held)
        to_next = n is not None and (not last or held_after.get(id(n), False))
        if from_before:
            _sub(e, "tie", type="stop")
        if to_next:
            _sub(e, "tie", type="start")
        _sub(e, "voice", 1)
        kind, dots, actual, normal = symbol(size) or ("quarter", 0, 1, 1)
        _sub(e, "type", kind)
        for _ in range(dots):
            _sub(e, "dot")
        if actual > 1:
            modification = _sub(e, "time-modification")
            _sub(modification, "actual-notes", actual)
            _sub(modification, "normal-notes", normal)
        notations = ET.Element("notations")
        if from_before:
            _sub(notations, "tied", type="stop")
        if to_next:
            _sub(notations, "tied", type="start")
        now += size
        if actual > 1 and open_at is None:
            open_at = now - size
            _sub(notations, "tuplet", type="start", bracket="yes")
        if open_at is not None and not _is_tuplet(now - open_at):
            _sub(notations, "tuplet", type="stop")
            open_at = None
        if n is not None:
            technical = _sub(notations, "technical")
            _sub(technical, "string", len(OPEN) - n.string)
            _sub(technical, "fret", n.fret)
        if len(notations):
            e.append(notations)
        if n is not None and first and not n.held:
            lyric = _sub(e, "lyric", number=1)
            _sub(lyric, "syllabic", "single")
            _sub(lyric, "text", n.name + ("" if n.sure else "?"))
