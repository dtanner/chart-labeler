"""The play-order spec: which systems and bars of the chart to play, in what order.

Systems are numbered per page from 0, bars per system from 0; pages from 1.
Every kind of line, each followed here by what it means (a spec holds only
the left part; explanations go on lines of their own starting with //):

    title: A Holly Jolly Christmas
    scan                         treat the pages as scans (noscan: as born-digital)
    group p2: 3 3 3 3            staves per system on page 2 (0 = drop a false staff)
    addstaff p5: 370 505         add staves the detector missed (top y, px at 200 dpi)
    staves p1: x20-1560 307 447  replace page 1's staves (x range, then top y of each)
    bars p4s1: 580 890 1145      set barline x positions for page 4 system 1
    setx p4s2: 150               set a system's left edge and find its barlines again
    keep 4: 1 3                  in 4-staff systems keep staves 1 and 3 (0 = top)
    keep p5s3: 0 1               the same for one system (or several: p5s3,p6s1)
    cut p3s0k0: - 1.75           band top/bottom of kept staff k, in staff heights from
                                 that staff's top/bottom line ('-' = automatic)
    2.0-5.0                      play page 2 system 0 through page 5 system 0
    # D.S. - back to the sign    a blue label row
    2.1.1-3.2                    from page 2 system 1 bar 1 through page 3 system 2
    3.0.0                        a single bar
    break                        start a new row
    newpage                      start a new page
    // a comment
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

Bar = tuple[int, int, int | None]  # page, system, bar (None = whole system)


class SpecError(ValueError):
    pass


@dataclass
class Edit:
    """A correction to the detected layout of one page or system."""
    kind: str  # staves, addstaff, group, bars, setx
    page: int
    system: int | None
    values: list[int]
    line: int


@dataclass
class Play:
    start: Bar
    end: Bar | None  # None: just the start (a whole system, or a single bar)
    line: int


@dataclass
class Label:
    text: str


@dataclass
class Break:
    new_page: bool = False


@dataclass
class Spec:
    title: str | None = None
    scan: bool | None = None  # None: decide from the PDF
    edits: list[Edit] = field(default_factory=list)
    keep: dict[int, list[int]] = field(default_factory=dict)  # staves per system -> kept staves
    keep_system: dict[tuple[int, int], list[int]] = field(default_factory=dict)
    cut: dict[tuple[int, int, int], tuple[float | None, float | None]] = field(default_factory=dict)
    items: list[Play | Label | Break] = field(default_factory=list)


_SYS = r"p(\d+)s(\d+)"
_PLACE = r"(\d+)\.(\d+)(?:\.(\d+))?"
_PLAY = re.compile(rf"{_PLACE}(?:\s*-\s*{_PLACE})?")


def _ints(text: str, line: int) -> list[int]:
    try:
        return [int(v) for v in text.split()]
    except ValueError:
        raise SpecError(f"line {line}: expected whole numbers, got {text!r}") from None


def parse(text: str) -> Spec:
    spec = Spec()
    for number, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("//"):
            continue
        if line.startswith("#"):
            spec.items.append(Label(line[1:].strip()))
        elif line.startswith("title:"):
            spec.title = line[6:].strip()
        elif line in ("scan", "noscan"):
            spec.scan = line == "scan"
        elif line in ("break", "newpage"):
            spec.items.append(Break(new_page=line == "newpage"))
        elif m := re.fullmatch(r"keep\s+(\S+):\s*(.*)", line):
            staves = _ints(m.group(2), number)
            if m.group(1).isdigit():
                spec.keep[int(m.group(1))] = staves
            else:
                for one in m.group(1).split(","):
                    sm = re.fullmatch(_SYS, one)
                    if not sm:
                        raise SpecError(f"line {number}: expected keep <staff count> or keep pNsM, got {raw!r}")
                    spec.keep_system[(int(sm.group(1)), int(sm.group(2)))] = staves
        elif m := re.fullmatch(rf"cut\s+{_SYS}k(\d+):\s*(\S+)\s+(\S+)", line):
            try:
                top, bot = (None if v == "-" else float(v) for v in m.group(4, 5))
            except ValueError:
                raise SpecError(f"line {number}: cut takes two numbers or '-', got {raw!r}") from None
            spec.cut[(int(m.group(1)), int(m.group(2)), int(m.group(3)))] = (top, bot)
        elif m := re.fullmatch(r"staves\s+p(\d+):\s*x(\d+)-(\d+)\s+(.*)", line):
            spec.edits.append(Edit("staves", int(m.group(1)), None,
                                   [int(m.group(2)), int(m.group(3))] + _ints(m.group(4), number), number))
        elif m := re.fullmatch(r"(addstaff|group)\s+p(\d+):\s*(.*)", line):
            spec.edits.append(Edit(m.group(1), int(m.group(2)), None, _ints(m.group(3), number), number))
        elif m := re.fullmatch(rf"(bars|setx)\s+{_SYS}:\s*(.*)", line):
            values = _ints(m.group(4), number)
            if m.group(1) == "setx" and len(values) != 1:
                raise SpecError(f"line {number}: setx takes one x position")
            spec.edits.append(Edit(m.group(1), int(m.group(2)), int(m.group(3)), values, number))
        elif m := _PLAY.fullmatch(line):
            g = [None if v is None else int(v) for v in m.groups()]
            start = (g[0], g[1], g[2])
            end = (g[3], g[4], g[5]) if g[3] is not None else None
            spec.items.append(Play(start, end, number))
        else:
            raise SpecError(f"line {number}: not understood: {raw!r}")
    return spec
