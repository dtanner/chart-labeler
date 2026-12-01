"""Lays out a linear chart: the systems and bars of a spec, cropped and re-flowed onto letter pages.

Each played system keeps its vocal staff (for the lyrics) and the piano bass
staff with its red letters; the piano treble staff is dropped. The crop of a
staff is a horizontal band whose edges are chosen in blank rows, so lyrics,
chord symbols and red letters stay whole and neighbouring bands never overlap.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from chart_labeler.linear.layout import Staff, System, barlines, dark_mask, detect_page, detect_scan_page, regroup
from chart_labeler.linear.spec import Break, Label, Play, Spec, SpecError

DPI = 200
PAGE_W, PAGE_H = 1700, 2200  # US letter at 200 dpi
MARGIN_X, MARGIN_TOP, MARGIN_BOTTOM = 90, 90, 90
GAP = 14  # between pieces of one row
BLUE = (20, 80, 200)
BLANK = 2  # a row with at most this much ink counts as blank


def _font(bold: bool, size: int) -> ImageFont.ImageFont:
    name = "Arial Bold.ttf" if bold else "Arial.ttf"
    try:
        return ImageFont.truetype(f"/System/Library/Fonts/Supplemental/{name}", size)
    except OSError:
        return ImageFont.load_default(size)


TITLE_FONT = _font(True, 40)
LABEL_FONT = _font(True, 30)
PAGE_FONT = _font(False, 22)


@dataclass
class Segment:
    page: int
    system: int
    first_bar: int | None  # None: from the start of the system
    last_bar: int | None  # None: to its end


class _Ink:
    """Ink rows of one page region, ignoring masked columns (braces, barlines)."""

    def __init__(self, ink: np.ndarray, columns: np.ndarray | None = None):
        self.ink, self.columns = ink, columns

    def rows(self, y0: int, y1: int, x0: int, x1: int) -> np.ndarray:
        sub = self.ink[y0:y1, x0:x1]
        if self.columns is not None:
            sub = sub[:, self.columns[x0:x1]]
        return sub.sum(1)

    def blank(self, y: int, x0: int, x1: int) -> bool:
        return self.rows(y, y + 1, x0, x1)[0] <= BLANK

    def largest_blank_centre(self, y0: float, y1: float, x0: int, x1: int, default: float) -> int:
        y0, y1 = max(0, int(y0)), min(self.ink.shape[0], int(y1))
        if y1 <= y0:
            return int(default)
        best, cur, start = (0, None), 0, None
        for i, b in enumerate(self.rows(y0, y1, x0, x1) <= BLANK):
            if b:
                if cur == 0:
                    start = i
                cur += 1
                if cur > best[0]:
                    best = (cur, start)
            else:
                cur = 0
        if best[1] is None:
            return int(default)
        return y0 + best[1] + best[0] // 2

    def least_ink_row(self, y0: float, y1: float, x0: int, x1: int, prefer: float, nearest: bool = False) -> int:
        """Centre of the largest (or the nearest to prefer) blank run, else the least inked row."""
        y0, y1 = int(y0), int(y1)
        if y1 <= y0:
            return int(prefer)
        rows = self.rows(y0, y1, x0, x1)
        runs, cur, start = [], 0, 0
        for i, v in enumerate(list(rows) + [999]):
            if v <= BLANK:
                if cur == 0:
                    start = i
                cur += 1
            else:
                if cur >= 5:
                    runs.append((cur, start))
                cur = 0
        if runs:
            if nearest:
                n, st = min(runs, key=lambda r: abs(y0 + r[1] + r[0] // 2 - prefer))
            else:
                n, st = max(runs)
            return y0 + st + n // 2
        low = rows.min()
        return min((y0 + i for i, v in enumerate(rows) if v <= low + BLANK), key=lambda y: abs(y - prefer))

    def first_blank(self, y: float, step: int, limit: float, x0: int, x1: int) -> int:
        y = int(y)
        while (y - limit) * step < 0 and 0 <= y < self.ink.shape[0]:
            if self.blank(y, x0, x1):
                return y
            y += step
        return int(limit)


class Chart:
    """A labelled chart's pages, their detected layout with the spec's corrections, and the play order."""

    def __init__(self, pages: dict[int, Image.Image], spec: Spec, scan: bool):
        self.images = {n: im.convert("RGB") for n, im in pages.items()}
        self.ink = {n: np.asarray(im).min(2) < 200 for n, im in self.images.items()}
        self.spec, self.scan = spec, scan
        self.title = spec.title or ""
        self.staves: dict[int, list[Staff]] = {}  # every staff of a page, top to bottom
        self.systems: dict[int, list[System]] = {}
        for n, im in self.images.items():
            if scan:
                self.systems[n], self.staves[n] = detect_scan_page(im)
            else:
                self.systems[n] = detect_page(im)
                self.staves[n] = [replace(t) for sy in self.systems[n] for t in sy.staves]
        for edit in spec.edits:
            self._apply(edit)
        self.order = [(p, s) for p in sorted(self.systems) for s in range(len(self.systems[p]))]
        self.items = self._resolve(spec.items)

    # ------------------------------------------------------------ layout edits

    def _apply(self, edit) -> None:
        p = edit.page
        if p not in self.systems:
            raise SpecError(f"line {edit.line}: the chart has no page {p}")
        if edit.kind == "staves":
            x0, x1, *tops = edit.values
            self.staves[p] = [Staff(y, y + 50, x0, x1, 12.5) for y in tops]
            self.systems[p] = [System([replace(t)]) for t in self.staves[p]]
        elif edit.kind == "addstaff":
            for y in edit.values:
                if not self.staves[p]:
                    raise SpecError(f"line {edit.line}: page {p} has no staff to copy the size of")
                ref = min(self.staves[p], key=lambda t: abs(t.top - y))
                if abs(ref.top - y) < ref.height:
                    continue  # detection found this staff already
                new = Staff(y, int(y + 4 * ref.sp), ref.x0, ref.x1, ref.sp)
                self.staves[p] = sorted(self.staves[p] + [new], key=lambda t: t.top)
                self.systems[p] = sorted(self.systems[p] + [System([replace(new)])], key=lambda sy: sy.staves[0].top)
        elif edit.kind == "group":
            if sum(edit.values) + edit.values.count(0) > len(self.staves[p]):
                raise SpecError(f"line {edit.line}: page {p} has only {len(self.staves[p])} staves")
            self.systems[p] = regroup(self.staves[p], edit.values)
            mask = None if self.scan else dark_mask(self.images[p])
            for sy in self.systems[p]:
                sy.bars = [] if self.scan else barlines(mask, sy)
        else:
            sy = self._system(p, edit.system, edit.line)
            if edit.kind == "bars":
                sy.bars = [(x - 2, x + 2) for x in edit.values]
            else:  # setx
                for t in sy.staves:
                    t.x0 = edit.values[0]
                if self.images[p].info.get("systems"):  # barlines from the page's drawing stay
                    sy.bars = [b for b in sy.bars if b[0] > sy.x0 + 12]
                else:
                    sy.bars = barlines(dark_mask(self.images[p]), sy)

    def _system(self, p: int, s: int, line: int) -> System:
        if p not in self.systems or not 0 <= s < len(self.systems[p]):
            raise SpecError(f"line {line}: there is no system {p}.{s}")
        return self.systems[p][s]

    def nbars(self, p: int, s: int) -> int:
        sy = self.systems[p][s]
        n = len(sy.bars)
        if not sy.bars or sy.bars[-1][1] < sy.staves[0].x1 - 30:
            n += 1  # the last bar has no barline of its own at the system's end
        return n

    def _resolve(self, items) -> list[Segment | Label | Break]:
        out: list[Segment | Label | Break] = []
        for it in items:
            if not isinstance(it, Play):
                out.append(it)
                continue
            start, end = it.start, it.end or it.start
            for p, s, b in (start, end):
                self._system(p, s, it.line)
                if b is not None and not 0 <= b < self.nbars(p, s):
                    raise SpecError(f"line {it.line}: system {p}.{s} has bars 0 to {self.nbars(p, s) - 1}, not {b}")
            i0, i1 = self.order.index(start[:2]), self.order.index(end[:2])
            if i1 < i0:
                raise SpecError(f"line {it.line}: {end[0]}.{end[1]} comes before {start[0]}.{start[1]}")
            b0 = start[2]
            b1 = end[2] if it.end else start[2]
            for i in range(i0, i1 + 1):
                p, s = self.order[i]
                out.append(Segment(p, s, b0 if i == i0 else None, b1 if i == i1 else None))
        return out

    # ------------------------------------------------------------ cropping

    def keep_for(self, p: int, s: int) -> list[int]:
        """Which staves of a system to keep: all but the piano treble (second from the bottom)."""
        n = len(self.systems[p][s].staves)
        if (p, s) in self.spec.keep_system:
            return self.spec.keep_system[(p, s)]
        if n in self.spec.keep:
            return self.spec.keep[n]
        if n >= 3:
            return [i for i in range(n) if i != n - 2]
        if n == 2:
            return [1]
        return [0]

    def _ink_for(self, p: int, s: int) -> tuple[_Ink, int, int]:
        """Ink of a system's page with its brace and barline columns masked, and its x range."""
        ink = self.ink[p]
        sy = self.systems[p][s]
        x0, x1 = sy.x0 - 40, sy.x1 + 20
        columns = np.ones(ink.shape[1], bool)
        columns[x0 : sy.x0 + 12] = False
        for b in sy.bars:
            columns[b[0] - 4 : b[1] + 5] = False
        columns[sy.x1 - 6 :] = False
        return _Ink(ink, columns), x0, x1

    def bands(self, p: int, s: int) -> list[tuple[int, int, int]]:
        """Vertical bands (y0, y1, staff top) of the kept staves of a system."""
        ink, x0, x1 = self._ink_for(p, s)
        page = self.systems[p]
        st = page[s].staves
        keep = self.keep_for(p, s)
        h = st[0].height
        out = []
        for k in keep:
            t = st[k]
            # top edge
            if k == 0 and (self.scan or s > 0):
                top = self.split(p, s - 1, ink, x0, x1) if s > 0 else max(0, t.top - 2.7 * h)
            elif k == 0:  # first system of a born-digital page
                top = ink.first_blank(t.top - 2.0 * h, -1, max(0, t.top - 2.8 * h), x0, x1)
                top = min(top, t.top - 0.9 * h)  # keep the chord symbols above the staff
            else:
                above = st[k - 1]
                if k - 1 in keep:
                    top = (above.bot + t.top) // 2
                else:
                    top = ink.least_ink_row(above.bot + 0.1 * h, t.top - 0.1 * h, x0, x1, (above.bot + t.top) / 2)
            # bottom edge
            if k == len(st) - 1 and (self.scan or s + 1 < len(page)):
                bot = self.split(p, s, ink, x0, x1) if s + 1 < len(page) else self.last_bottom(ink, t, h, x0, x1)
            elif k == len(st) - 1:  # last system of a born-digital page
                hi = t.bot + 2.6 * h
                bot = ink.largest_blank_centre(t.bot + 0.15 * h, hi, x0, x1, -1)
                if bot < 0:
                    bot = ink.least_ink_row(t.bot + 0.9 * h, hi, x0, x1, t.bot + 1.1 * h)
                bot = max(bot, t.bot + 0.9 * h)
            else:
                below = st[k + 1]
                if k + 1 in keep:
                    bot = (t.bot + below.top) // 2
                else:
                    # Lyrics hang below a vocal staff: cut at the blank row nearest the dropped staff.
                    bot = ink.least_ink_row(t.bot + 0.1 * h, below.top - 0.1 * h, x0, x1, below.top, nearest=True)
            if k == 0 and s > 0 and not (self.spec.cut.get((p, s, 0)) or (None,))[0]:
                # Do not reach above the previous system's band when its bottom was set by hand.
                pst = page[s - 1].staves
                pov = self.spec.cut.get((p, s - 1, len(pst) - 1))
                if pov and pov[1] is not None:
                    top = max(top, pst[-1].bot + pov[1] * pst[0].height)  # as the bottom was cut
            ov = self.spec.cut.get((p, s, k))
            if ov:
                top = t.top + ov[0] * h if ov[0] is not None else top
                bot = t.bot + ov[1] * h if ov[1] is not None else bot
            out.append((int(top), int(bot), t.top))
        for j in range(1, len(out)):
            # A strip that was stretched down pushes the next one's top: no rows twice.
            if out[j][0] < out[j - 1][1]:
                out[j] = (out[j - 1][1], out[j][1], out[j][2])
        return out

    def last_bottom(self, ink: _Ink, t: Staff, h: float, x0: int, x1: int) -> int:
        """Bottom of the last system on a page: the first run of blank rows past its red letters.

        h is the system's staff height, measured on its first staff.
        """
        y, limit, run = int(t.bot + 0.9 * h), min(ink.ink.shape[0] - 1, int(t.bot + 3.2 * h)), 0
        while y < limit:
            run = run + 1 if ink.blank(y, x0, x1) else 0
            if run >= 14:
                return y - 7
            y += 1
        return int(t.bot + 2.2 * h)

    def split(self, p: int, s: int, ink: _Ink, x0: int, x1: int) -> int:
        """The one cut line shared by system s and s+1: the first clear gap below the lowest red letter."""
        a, b = self.systems[p][s].staves[-1], self.systems[p][s + 1].staves[0]
        h = a.height
        lo, hi = a.bot + 0.9 * h, b.top - 1.0 * h
        if hi <= lo:
            return int((a.bot + b.top) / 2)
        arr = np.asarray(self.images[p])[int(a.bot) : int(a.bot + 3.3 * h), x0:x1].astype(int)
        red = ((arr[..., 0] > 170) & (arr[..., 1] < 110) & (arr[..., 2] < 110)).sum(1) > 0
        red_rows = np.where(red)[0]
        start = max(int(lo), int(a.bot) + (int(red_rows[-1]) + 3 if len(red_rows) else 0))
        run = 0
        for i, v in enumerate(ink.rows(start, int(hi), x0, x1)):
            run = run + 1 if v <= BLANK else 0
            if run >= 6:
                return start + i - 3
        return ink.least_ink_row(lo, hi, x0, x1, lo + 0.35 * (hi - lo))

    def xspan(self, seg: Segment) -> tuple[int, int]:
        sy = self.systems[seg.page][seg.system]
        bars = sy.bars
        lefts = [sy.x0 - 45] + [b[0] - 3 for b in bars]
        rights = [b[1] + 3 for b in bars] + [sy.x1 + 8]
        if bars and bars[-1][1] >= sy.x1 - 30:
            rights[len(bars) - 1] = sy.x1 + 8
        first = 0 if seg.first_bar is None else seg.first_bar
        last = self.nbars(seg.page, seg.system) - 1 if seg.last_bar is None else seg.last_bar
        return lefts[first], rights[last]

    def piece(self, seg: Segment) -> list[tuple[Image.Image, int]]:
        """Crops of a segment, one per kept staff, each with its staff top's y in the crop."""
        im, ink = self.images[seg.page], self.ink[seg.page]
        xa, xb = self.xspan(seg)
        bands = self.bands(seg.page, seg.system)
        if self.scan:
            # Trim page-edge shadows: columns that are mostly ink.
            sy = self.systems[seg.page][seg.system]
            frac = ink[bands[0][0] : bands[-1][1]].mean(0)
            for x in range(sy.x0 - 6, max(0, xa) - 1, -1):
                if frac[max(0, x - 8) : x + 1].min() > 0.6:
                    xa = x + 3
                    break
            for x in range(sy.x1 + 6, min(ink.shape[1] - 1, xb) + 1):
                if frac[x : x + 9].min() > 0.6:
                    xb = x - 3
                    break
        out = []
        for y0, y1, staff_top in bands:
            crop = Image.new("RGB", (xb - xa, y1 - y0), "white")  # white where the crop leaves the page
            cx0, cy0, cx1, cy1 = max(0, xa), max(0, y0), min(im.width, xb), min(im.height, y1)
            crop.paste(im.crop((cx0, cy0, cx1, cy1)), (cx0 - xa, cy0 - y0))
            out.append((crop, staff_top - y0))
        return out

    # ------------------------------------------------------------ page layout

    def render(self, items: list[Segment | Label | Break] | None = None) -> list[Image.Image]:
        items = self.items if items is None else items
        usable = PAGE_W - 2 * MARGIN_X
        rows: list = []  # ("label", text) | ("music", pieces) | ("newpage",)
        cur: list = []
        cur_w = 0

        def flush():
            nonlocal cur, cur_w
            if cur:
                rows.append(("music", cur))
            cur, cur_w = [], 0

        for it in items:
            if isinstance(it, Label):
                flush()
                rows.append(("label", it.text))
            elif isinstance(it, Break):
                flush()
                if it.new_page:
                    rows.append(("newpage",))
            else:
                pc = self.piece(it)
                w = pc[0][0].width
                # A row holds pieces with the same number of staves, as many as fit.
                if cur and (cur_w + GAP + w > usable or len(pc) != len(cur[0])):
                    flush()
                cur.append(pc)
                cur_w += w + (GAP if cur_w else 0)
        flush()

        images = []
        for r in rows:
            if r[0] != "music":
                images.append(r)
                continue
            images.append(("music", self._row_image(r[1], usable)))

        pages: list[Image.Image] = []
        y = 0

        def new_page():
            nonlocal y
            pages.append(Image.new("RGB", (PAGE_W, PAGE_H), "white"))
            y = MARGIN_TOP
            if len(pages) == 1:
                ImageDraw.Draw(pages[0]).text((MARGIN_X, y), f"{self.title} — Bass (linear, no jumps)",
                                              fill="black", font=TITLE_FONT)
                y += 70

        new_page()
        for i, it in enumerate(images):
            if it[0] == "newpage":
                new_page()
            elif it[0] == "label":
                # Keep a label on the same page as the row after it.
                nxt = images[i + 1][1] if i + 1 < len(images) and images[i + 1][0] == "music" else None
                if y + 50 + (nxt.height if nxt else 0) > PAGE_H - MARGIN_BOTTOM:
                    new_page()
                y += 12
                ImageDraw.Draw(pages[-1]).text((MARGIN_X, y), it[1], fill=BLUE, font=LABEL_FONT)
                y += 42
            else:
                row = it[1]
                if y + row.height > PAGE_H - MARGIN_BOTTOM:
                    new_page()
                pages[-1].paste(row, (MARGIN_X, y))
                y += row.height + 6
        for k, pg in enumerate(pages):
            ImageDraw.Draw(pg).text((PAGE_W - MARGIN_X - 100, PAGE_H - 60), f"page {k + 1}/{len(pages)}",
                                    fill=(110, 110, 110), font=PAGE_FONT)
        return pages

    @staticmethod
    def _row_image(pieces: list, usable: int) -> Image.Image:
        """Pieces side by side, each staff band aligned on its staff top, with grey separators."""
        bands = []
        for j in range(len(pieces[0])):
            off = max(pc[j][1] for pc in pieces)
            below = max(pc[j][0].height - pc[j][1] for pc in pieces)
            band = Image.new("RGB", (sum(pc[j][0].width for pc in pieces) + GAP * (len(pieces) - 1), off + below), "white")
            x = 0
            for pc in pieces:
                band.paste(pc[j][0], (x, off - pc[j][1]))
                x += pc[j][0].width + GAP
            bands.append(band)
        width, height = max(b.width for b in bands), sum(b.height for b in bands)
        row = Image.new("RGB", (width, height), "white")
        y = 0
        for b in bands:
            row.paste(b, (0, y))
            y += b.height
        if len(pieces) > 1:
            d = ImageDraw.Draw(row)
            x = 0
            for pc in pieces[:-1]:
                x += pc[0][0].width
                d.line([x + GAP // 2, 10, x + GAP // 2, height - 10], fill=(150, 150, 150), width=2)
                x += GAP
        if width > usable:
            row = row.resize((usable, int(height * usable / width)), Image.LANCZOS)
        return row
