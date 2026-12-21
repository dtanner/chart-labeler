"""Draws the bass line of a linear chart as a tab staff, in place of the printed bass staff.

Every fret number stands where its note is printed, so it lines up with the vocal staff and
the lyrics above it, whatever the recognition made of the rhythm. The signs under the staff
show each note's length: nothing for a whole note, a short stem for a half, a long one for a
quarter, flags for shorter notes. They are left out in a bar whose rhythm does not add up.
"""

from __future__ import annotations

from fractions import Fraction

import numpy as np
from PIL import Image, ImageDraw

from chart_labeler.linear.draft import turned
from chart_labeler.tab import OPEN, UNSURE, Note, Tab, symbol

SPACE = 19  # between the lines, in pixels at the layout's size
ABOVE, STEMS, NAMES, BELOW = 16, 34, 30, 10
HEIGHT = ABOVE + SPACE * (len(OPEN) - 1) + SPACE // 2 + STEMS + NAMES + BELOW
USUAL = 12.5  # pixels between the staff lines of a letter-size chart, at most
RED = (215, 0, 0)
FLAGS = {"eighth": 1, "16th": 2, "32nd": 3, "64th": 4, "128th": 5}


class TabStaves:
    """The notes of a tab by the system of the chart they are printed in."""

    def __init__(self, chart, tab: Tab, angles: dict[int, float], scale: float):
        self.notes: dict[tuple[int, int], list[tuple[float, Note]]] = {}
        self.heads: dict[tuple[int, int], list[tuple[float, float]]] = {}
        self.lost: list[Note] = []  # notes whose staff the layout did not find
        if chart.scan:
            for p, systems in chart.systems.items():
                for sy in systems:
                    sy.bars = _on_print(chart.ink[p], sy)
        for n in tab.printed:
            x, y = turned(n.x * scale, n.y * scale, angles.get(n.page, 0.0), chart.images[n.page].size)
            near = [(abs(sy.staves[-1].bot - y), s) for s, sy in enumerate(chart.systems[n.page])
                    if abs(sy.staves[-1].bot - y) < 1.2 * sy.staves[-1].height]
            if near:
                self.notes.setdefault((n.page, min(near)[1]), []).append((x, n))
                self.heads.setdefault((n.page, min(near)[1]), []).append((x, y + (n.head - n.y) * scale))
            else:
                self.lost.append(n)

    def empty(self, chart) -> list[tuple[int, int]]:
        """The played systems without a single note: the bass may rest, or was not read."""
        from chart_labeler.linear.compose import Segment

        played = {(i.page, i.system) for i in chart.items if isinstance(i, Segment)}
        return sorted(played - set(self.notes))

    def without_bass(self, chart, page: int, system: int, im: Image.Image, z: int, top: int) -> tuple[Image.Image, int]:
        """The page picture without the bass staff printed above a system, and the row where the
        system's first strip should start so that it holds everything else printed there, such
        as chord names close under that staff."""
        if system == 0:
            return im, top
        import cv2

        above, first = chart.systems[page][system - 1], chart.systems[page][system].staves[0]
        bass = above.staves[-1]
        y0, y1 = bass.top, first.top - int(0.5 * first.height)
        ink = chart.ink[page][y0:y1]
        _, parts, stats, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8)
        drop = set(np.unique(parts[: bass.bot - bass.top + 3]))
        for x, y in self.heads.get((page, system - 1), []):
            r = int(0.6 * bass.sp)
            cy, cx = int(y) - y0, int(x)
            drop |= set(np.unique(parts[max(0, cy - r) : max(0, cy + r), max(0, cx - r) : cx + r]))
        for i, (bx, by, w, h, area) in enumerate(stats):
            # A tie is thin everywhere; joined letters of a chord name are not.
            tie = (w > 3 * bass.sp and h < 2 * bass.sp and by < bass.bot - y0 + 1.6 * bass.height
                   and (parts[by : by + h, bx : bx + w] == i).sum(0).max() <= 0.6 * bass.sp)
            dot = max(w, h) < 0.8 * bass.sp and any(
                0 < bx - x < 3 * bass.sp and abs(by + h / 2 - (y - y0)) < 1.2 * bass.sp
                for x, y in self.heads.get((page, system - 1), []))
            accidental = w < 1.6 * bass.sp and 1.5 * bass.sp < h < 4 * bass.sp and any(
                0.4 * bass.sp < x - (bx + w) < 2 * bass.sp and abs(by + h / 2 - (y - y0)) < 1.2 * bass.sp
                for x, y in self.heads.get((page, system - 1), []))
            if area < 12 or tie or dot or accidental:
                drop.add(i)
        drop.discard(0)
        keep = ink & ~np.isin(parts, list(drop))
        rows = np.flatnonzero(keep[:, max(0, above.x0 - 40) : above.x1 + 20].sum(1) > 1)
        start = y0 + int(rows[0]) - 5 if len(rows) else y1
        gone = ((~keep) & ink).astype(np.uint8)
        gone = cv2.dilate(gone, np.ones((5, 5), np.uint8)) & ~cv2.dilate(keep.astype(np.uint8), np.ones((3, 3), np.uint8))
        mask = Image.fromarray(gone * 255).resize((gone.shape[1] * z, gone.shape[0] * z), Image.NEAREST)
        im = im.copy()
        im.paste("white", (0, y0 * z), mask.crop((0, 0, min(mask.width, im.width), mask.height)))
        return im, max(start, bass.bot + 2)

    def strip(self, chart, page: int, system: int, xa: int, xb: int, z: int) -> tuple[Image.Image, int]:
        """The tab of a system between two x positions, and the y of its top line, z times the
        layout's size."""
        from chart_labeler.linear.compose import _font

        sy = chart.systems[page][system]
        u = z * max(1.0, sy.staves[-1].sp / USUAL)  # on pages larger than letter size the tab grows with the print
        im = Image.new("RGB", ((xb - xa) * z, round(HEIGHT * u)), "white")
        d = ImageDraw.Draw(im)
        top, bottom = round(ABOVE * u), round((ABOVE + SPACE * (len(OPEN) - 1)) * u)
        left, right = max(0, sy.x0 - xa) * z, (min(sy.x1, xb) - xa) * z
        for line in range(len(OPEN)):
            y = top + line * SPACE * u
            d.line([left, y, right, y], fill=(130, 130, 130), width=round(u))
        inner = [(b[0] + b[1]) / 2 for b in sy.bars if b[1] < sy.x1 - 80]  # the last one is the staff's end
        for x in [sy.x0] + inner + [sy.x1]:
            if xa <= x <= xb:
                at = min(max(round((x - xa) * z), z), im.width - 2 * round(u))
                d.line([at, top, at, bottom], fill="black", width=2 * round(u))
        if xa <= sy.x0:
            for i, letter in enumerate("TAB"):
                d.text((left + 14 * u, top + (i + 0.5) * SPACE * u), letter, fill="black", font=_font(True, round(18 * u)),
                       anchor="mm")

        fret_font = _font(True, round(25 * u))
        here = sorted(((x, n) for x, n in self.notes.get((page, system), []) if xa <= x < xb), key=lambda p: p[0])
        for i, (x, n) in enumerate(here):
            at = (x - xa) * z
            y = top + (len(OPEN) - 1 - n.string) * SPACE * u
            colour = "black" if n.sure else UNSURE
            text = f"({n.fret})" if n.held else str(n.fret)
            x0, y0, x1, y1 = d.textbbox((at, y), text, font=fret_font, anchor="mm")
            d.rectangle([x0 - z, y0 - z, x1 + z, y1 + z], fill="white")
            d.text((at, y), text, fill=colour, font=fret_font, anchor="mm")
            self._length(d, n, at, bottom + (SPACE // 2 + 4) * u, u)
            if n.held:
                continue
            # Names of close notes shrink rather than touch.
            room = min([abs(o - x) for o, m in here[max(0, i - 1):i] + here[i + 1:i + 2] if not m.held], default=99)
            name = n.name + ("" if n.sure else "?")
            size = 25
            while size > 13 and _font(True, size).getlength(name) * u / z > room - 2:
                size -= 1
            d.text((at, bottom + (SPACE // 2 + STEMS + NAMES // 2) * u), name, fill=RED if n.sure else UNSURE,
                   font=_font(True, round(size * u)), anchor="mm")
        return im, top

    @staticmethod
    def _length(d: ImageDraw.ImageDraw, n: Note, x: float, y: float, z: float) -> None:
        from chart_labeler.linear.compose import _font

        shape = symbol(n.length) if n.timed and n.length > Fraction(0) else None
        if shape is None:
            return
        kind, dots, actual, _ = shape
        foot = y + 24 * z
        if kind not in ("whole", "breve"):
            d.line([x, y + (12 if kind == "half" else 0) * z, x, foot], fill="black", width=round(2 * z))
        for flag in range(FLAGS.get(kind, 0)):
            at = foot - flag * 6 * z
            d.line([x, at, x + 9 * z, at - 7 * z], fill="black", width=round(3 * z))
        for dot in range(dots):
            cx = x + (8 + 7 * dot) * z
            d.ellipse([cx - 2 * z, foot - 18 * z, cx + 2 * z, foot - 14 * z], fill="black")
        if actual > 1:
            d.text((x - 7 * z, foot - 5 * z), str(actual), fill="black", font=_font(False, round(13 * z)), anchor="mm")


def _on_print(ink: np.ndarray, sy) -> list[tuple[int, int]]:
    """A scan's barlines, moved from where homr roughly saw them to the printed lines: the column
    nearby that is inked over the height of the staves."""
    out = []
    for b0, b1 in sy.bars:
        x = (b0 + b1) // 2
        near = range(max(1, x - 45), min(ink.shape[1] - 2, x + 45) + 1)
        cover = {at: round(float(np.mean([_cover(ink, t, at) for t in sy.staves])), 2) for at in near}
        at = max(near, key=lambda c: (cover[c], -abs(c - x)), default=x)
        out.append((at - 2, at + 2) if cover.get(at, 0) >= 0.8 else (b0, b1))
    return out


def _cover(ink: np.ndarray, staff, x: int) -> float:
    """How much of the staff's height is inked at x. A staff that is still a little crooked lies
    some rows higher or lower there."""
    reach = 10
    column = ink[max(0, staff.top - reach) : staff.bot + reach + 1, x - 1 : x + 2].any(1)
    size = staff.bot - staff.top + 1
    return max(float(column[i : i + size].mean()) for i in range(max(1, len(column) - size + 1)))
