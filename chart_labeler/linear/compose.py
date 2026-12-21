"""Lays out a linear chart: the systems and bars of a spec, cropped and re-flowed onto new pages.

Each played system keeps its vocal staff (for the lyrics) and the piano bass
staff with its red letters; the piano treble staff is dropped. The crop of a
staff is a horizontal band whose edges are chosen in blank rows, so lyrics,
chord symbols and red letters stay whole and neighbouring bands never overlap.
With a tab (chart_labeler.linear.tabstaff), its staff takes the place of the bass staff.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from chart_labeler.linear.layout import Staff, System, barlines, dark_mask, detect_page, detect_scan_page, regroup
from chart_labeler.linear.spec import Break, Label, Play, Spec, SpecError

DPI = 200
GAP = 14  # between pieces of one row
BLUE = (20, 80, 200)
BLANK = 2  # a row with at most this much ink counts as blank


def _font(bold: bool, size: int) -> ImageFont.ImageFont:
    name = "Arial Bold.ttf" if bold else "Arial.ttf"
    try:
        return ImageFont.truetype(f"/System/Library/Fonts/Supplemental/{name}", size)
    except OSError:
        return ImageFont.load_default(size)


@dataclass(frozen=True)
class Sheet:
    """The pages to lay a chart out on, in pixels."""

    width: int
    height: int
    margin_x: int
    margin_top: int
    margin_bottom: int
    ppi: int
    fill: bool = False  # enlarge the music until its longest row fills the width

    def px(self, n: float) -> int:
        """A length given in pixels at DPI."""
        return round(n * self.ppi / DPI)


LETTER = Sheet(1700, 2200, 90, 90, 90, DPI)


def screen_sheet(width: int, height: int, ppi: int) -> Sheet:
    """Pages that fill a screen: next to no margin, with the page number in the bottom one."""
    return Sheet(width, height, 20, 20, 44, ppi, fill=True)


GIVE = 10  # percent of the zoom that may be given up to save page turns


def give_way(zoom: float, pages: Callable[[float], int]) -> float:
    """The zoom, or one up to GIVE percent smaller when that saves a fifth of the pages
    (as when three rows just miss fitting on a screen)."""
    best, most = zoom, pages(zoom)
    fewest = most
    for percent in range(1, GIVE + 1):
        z = zoom * (1 - percent / 100)
        n = pages(z)
        if n <= 0.8 * most and n <= 0.9 * fewest:
            best, fewest = z, n
    return best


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
        self.detail, self.zoom = self.images.__getitem__, 1  # the page pictures strips are cut from, and their scale
        self.title = spec.title or ""
        self.keep_piano = False  # keep both staves of a system without a voice
        self.tab = None  # a tabstaff.TabStaves to draw instead of the bass staves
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
        """Which staves of a system to keep: all but the piano treble (second from the bottom).
        With keep_piano the treble stays where there is no voice above it."""
        n = len(self.systems[p][s].staves)
        if (p, s) in self.spec.keep_system:
            return self.spec.keep_system[(p, s)]
        if n in self.spec.keep:
            return self.spec.keep[n]
        if n >= 3:
            return [i for i in range(n) if i != n - 2]
        if n == 2:
            return [0, 1] if self.keep_piano else [1]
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
        """Crops of a segment, one per kept staff, each with its staff top's y in the crop.
        Both are zoom times the layout's size."""
        im, ink, z = self.detail(seg.page), self.ink[seg.page], self.zoom
        xa, xb = self.xspan(seg)
        bands = self.bands(seg.page, seg.system)
        if self.tab and len(bands) > 1 and self.keep_for(seg.page, seg.system)[0] == 0:
            im, top = self.tab.without_bass(self, seg.page, seg.system, im, z, bands[0][0])
            bands[0] = (top, *bands[0][1:])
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
            left, top, right, bottom = xa * z, y0 * z, xb * z, y1 * z
            crop = Image.new("RGB", (right - left, bottom - top), "white")  # white where the crop leaves the page
            cx0, cy0, cx1, cy1 = max(0, left), max(0, top), min(im.width, right), min(im.height, bottom)
            crop.paste(im.crop((cx0, cy0, cx1, cy1)), (cx0 - left, cy0 - top))
            out.append((crop, (staff_top - y0) * z))
        staves = self.systems[seg.page][seg.system].staves
        bass = len(staves) - 1
        if self.tab and bass in self.keep_for(seg.page, seg.system) and (
                bass or (seg.page, seg.system) in self.tab.notes):  # a lone staff may be the voice's
            out[-1] = self.tab.strip(self, seg.page, seg.system, xa, xb, z)
        return out

    # ------------------------------------------------------------ page layout

    def render(self, items: list[Segment | Label | Break] | None = None, sheet: Sheet = LETTER) -> list[Image.Image]:
        items = self.items if items is None else items
        px, gap = sheet.px, GAP * self.zoom
        title_font, label_font, page_font = _font(True, px(40)), _font(True, px(30)), _font(False, px(22))
        room = sheet.width - 2 * sheet.margin_x  # for a row, on the page
        usable, scale = room, 1.0  # for a row before it is scaled, and the scale
        if sheet.fill:
            spans = [self.xspan(Segment(it.page, it.system, None, None)) for it in items if isinstance(it, Segment)]
            usable = max((xb - xa for xa, xb in spans), default=room) * self.zoom
            scale = room / usable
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
                if cur and (cur_w + gap + w > usable or len(pc) != len(cur[0])):
                    flush()
                cur.append(pc)
                cur_w += w + (gap if cur_w else 0)
        flush()

        rows = [("music", self._row_image(r[1], self.zoom)) if r[0] == "music" else r for r in rows]
        # A row may share its page with the title and a label; on a screen it is never taller
        # than what they leave.
        bottom = sheet.height - sheet.margin_bottom
        tallest = bottom - sheet.margin_top - px(70) - px(54)

        def size(row: Image.Image, scale: float) -> tuple[int, int]:
            fitted = min(scale, room / row.width, tallest / row.height if sheet.fill else scale)
            return min(room, round(row.width * fitted)), int(row.height * fitted)

        def place(scale: float) -> list[tuple[int, int]]:
            """The page (from 0) and y of each row."""
            page, y = 0, sheet.margin_top + px(70)
            out = []
            for i, it in enumerate(rows):
                if it[0] == "newpage":
                    page, y = page + 1, sheet.margin_top
                    out.append((page, y))
                elif it[0] == "label":
                    # Keep a label on the same page as the row after it.
                    music = i + 1 < len(rows) and rows[i + 1][0] == "music"
                    after = size(rows[i + 1][1], scale)[1] if music else 0
                    if y + px(54 if sheet.fill else 50) + after > bottom:
                        page, y = page + 1, sheet.margin_top
                    out.append((page, y + px(12)))
                    y += px(12) + px(42)
                else:
                    height = size(it[1], scale)[1]
                    if y + height > bottom:
                        page, y = page + 1, sheet.margin_top
                    out.append((page, y))
                    y += height + px(6)
            return out

        if sheet.fill:
            scale = give_way(scale, lambda s: max((p for p, _ in place(s)), default=0) + 1)
        places = place(scale)
        pages = [Image.new("RGB", (sheet.width, sheet.height), "white")
                 for _ in range(max((p for p, _ in places), default=0) + 1)]
        title = f"{self.title} — Bass {'tab ' if self.tab else ''}(linear, no jumps)"
        if sheet.fill and title_font.getlength(title) > room:
            title_font = _font(True, int(px(40) * room / title_font.getlength(title)))
        ImageDraw.Draw(pages[0]).text((sheet.margin_x, sheet.margin_top), title, fill="black", font=title_font)
        for it, (p, y) in zip(rows, places):
            if it[0] == "label":
                ImageDraw.Draw(pages[p]).text((sheet.margin_x, y), it[1], fill=BLUE, font=label_font)
            elif it[0] == "music":
                row, fitted = it[1], size(it[1], scale)
                pages[p].paste(row if fitted == row.size else row.resize(fitted, Image.LANCZOS), (sheet.margin_x, y))
        for k, pg in enumerate(pages):
            at = (sheet.width - sheet.margin_x - px(100), sheet.height - (px(26) if sheet.fill else 60))
            ImageDraw.Draw(pg).text(at, f"page {k + 1}/{len(pages)}", fill=(110, 110, 110), font=page_font)
        return pages

    @staticmethod
    def _row_image(pieces: list, zoom: int) -> Image.Image:
        """Pieces side by side, each staff band aligned on its staff top, with grey separators."""
        gap = GAP * zoom
        bands = []
        for j in range(len(pieces[0])):
            off = max(pc[j][1] for pc in pieces)
            below = max(pc[j][0].height - pc[j][1] for pc in pieces)
            width = sum(pc[j][0].width for pc in pieces) + gap * (len(pieces) - 1)
            band = Image.new("RGB", (width, off + below), "white")
            x = 0
            for pc in pieces:
                band.paste(pc[j][0], (x, off - pc[j][1]))
                x += pc[j][0].width + gap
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
                d.line([x + gap // 2, 10 * zoom, x + gap // 2, height - 10 * zoom], fill=(150, 150, 150), width=2 * zoom)
                x += gap
        return row
