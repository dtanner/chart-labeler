"""Linear charts: a labelled chart laid out in performance order, with every jump unrolled.

Repeats, endings, D.S./D.C. and codas are written out in the order they are
played, so the chart reads straight through. The play order comes from a spec
(see chart_labeler.linear.spec), or is drafted from the chart's own marks
(see chart_labeler.linear.draft).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import pymupdf
from PIL import Image, ImageDraw, ImageFont

from chart_labeler.linear.check import Issue, fix, page_words
from chart_labeler.linear.compose import DPI, LETTER, Chart, Sheet
from chart_labeler.linear.draft import draft, homr_layout, page_text, staves_in_pixels
from chart_labeler.linear.layout import (dark_mask, deskew, find_scan_staves, find_staves, scan_dark, skew_angle,
                                         systems_in_pixels)
from chart_labeler.linear.spec import Label, Spec, SpecError, parse
from chart_labeler.linear.tabstaff import TabStaves
from chart_labeler.tab import Note, Tab
from chart_labeler.vector import page_systems, repeat_signs

__all__ = ["Pages", "Result", "SpecError", "linearize", "load_pages", "parse"]

DETAIL = 2  # strips for a screen are cut from pages drawn this many times larger than DPI


@dataclass
class Result:
    pages: int  # pages written
    scan: bool
    draft_spec: Path | None = None  # written when there was no spec
    jumps: list[str] = field(default_factory=list)  # the drafted order's labels
    notes: list[str] = field(default_factory=list)  # marks the draft could not follow
    previews: list[Path] = field(default_factory=list)
    fixed: list[Issue] = field(default_factory=list)  # strip edges moved to keep words and letters whole
    problems: list[Issue] = field(default_factory=list)  # crops the checks could not fix
    lost: list[Note] = field(default_factory=list)  # notes of the tab whose staff was not found
    empty: list[tuple[int, int]] = field(default_factory=list)  # page, system without a note in the tab


def render_pages(doc: pymupdf.Document) -> dict[int, Image.Image]:
    out = {}
    for number, page in enumerate(doc, start=1):
        pix = page.get_pixmap(dpi=DPI, alpha=False)
        out[number] = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
        out[number].info["vector"] = not _is_raster(page)
        # A page drawn with a music font gives its staves and barlines exactly (layout.detect_page).
        drawn = page_systems(page) if out[number].info["vector"] else None
        if drawn:
            out[number].info["systems"] = systems_in_pixels(drawn, DPI / 72)
    return out


def _is_raster(page: pymupdf.Page) -> bool:
    """A page that is one picture covering it, with next to no vector drawing."""
    area = page.rect.width * page.rect.height
    covered = max((r.width * r.height for img in page.get_images() for r in page.get_image_rects(img[0])),
                  default=0)
    return covered > 0.9 * area and len(page.get_drawings()) < 20


def looks_scanned(doc: pymupdf.Document, images: dict[int, Image.Image]) -> bool:
    """Whether the chart is a scan or photo, whose staff lines are not straight across the page.

    A raster page made from a clean digital score still has straight lines; it
    is a scan when the scan detector finds more staves than the straight one.
    """
    raster = [n for n, page in enumerate(doc, start=1) if _is_raster(page)]
    if len(raster) < len(images) / 2:
        return False
    straight = sum(len(find_staves(dark_mask(images[n]))) for n in raster)
    curved = sum(len(find_scan_staves(scan_dark(deskew(images[n])))) for n in raster)
    return curved > straight


@dataclass
class Pages:
    """A chart's page images for layout detection; a scan's are straightened."""

    images: dict[int, Image.Image]
    scan: bool
    angles: dict[int, float]  # how far each page of a scan was turned


def load_pages(doc: pymupdf.Document, scan: bool | None = None) -> Pages:
    images = render_pages(doc)
    scan = looks_scanned(doc, images) if scan is None else scan
    angles = {}
    if scan:
        angles = {n: skew_angle(im) for n, im in images.items()}
        images = {n: deskew(im, angles[n]) for n, im in images.items()}
    return Pages(images, scan, angles)


def _detail(doc: pymupdf.Document, angles: dict[int, float]):
    """Draws a page DETAIL times larger than the layout's image of it."""
    @lru_cache(maxsize=3)
    def draw(number: int) -> Image.Image:
        im = doc[number - 1].get_pixmap(dpi=DETAIL * DPI, alpha=False).pil_image()
        return deskew(im, angles[number]) if number in angles else im
    return draw


def _save(pages: list[Image.Image], path: Path, ppi: int, lossless: bool) -> None:
    if not lossless:
        pages[0].save(path, format="PDF", save_all=True, append_images=pages[1:], resolution=ppi)
        return
    out = pymupdf.open()
    for im in pages:
        page = out.new_page(width=im.width * 72 / ppi, height=im.height * 72 / ppi)
        page.insert_image(page.rect, pixmap=pymupdf.Pixmap(pymupdf.csRGB, im.width, im.height, im.tobytes(), False))
    out.save(path, garbage=3, deflate=True)


def linearize(src: Path, dst: Path, spec: Spec | None, title: str, work: Path,
              staves: dict[int, list] | None = None, sheet: Sheet = LETTER, tab: Tab | None = None) -> Result:
    """Writes the linear chart of the labelled PDF src to dst.

    Without a spec the play order is drafted from the chart's marks: homr's staves
    (staves, per page, in points) and the PDF's text. The draft and page previews
    marked with system and bar numbers are written to work, for correcting it.
    Strips that would cut off lyrics or note names are stretched (chart_labeler.linear.check).
    With a tab, its staff is drawn in place of the printed bass staff.
    """
    doc = pymupdf.open(src)
    loaded = load_pages(doc, spec.scan if spec else None)
    images, scan, angles = loaded.images, loaded.scan, loaded.angles
    result = Result(0, scan)
    if spec is None:
        detected = Chart(images, Spec(scan=scan), scan)
        read = staves_in_pixels(staves or {})
        grouping = homr_layout(detected, read, angles) if scan else []
        if grouping:
            detected = Chart(images, parse("\n".join(["scan"] + grouping)), scan)
        drafted = draft(detected, title, read, angles, page_text(detected, doc), {} if scan else repeat_signs(doc))
        drafted.spec = drafted.spec.replace("\nscan\n", "\n".join(["\nscan"] + grouping) + "\n", 1)
        spec = parse(drafted.spec)
        work.mkdir(parents=True, exist_ok=True)
        result.draft_spec = work / "draft-spec.txt"
        result.draft_spec.write_text(drafted.spec)
        result.jumps = [it.text for it in spec.items if isinstance(it, Label)]
        result.notes = drafted.notes
    chart = Chart(images, spec, scan)
    chart.title = spec.title or title
    # A tab has no rests or chord names of its own: where nobody sings, the piano's upper staff shows them.
    chart.keep_piano = tab is not None
    result.fixed, result.problems = fix(chart, page_words(chart, doc))
    if result.draft_spec:
        lines = [i.spec_line() for i in result.fixed]
        if lines:
            with result.draft_spec.open("a") as f:
                f.write("// strip edges moved by the crop checks\n" + "\n".join(sorted(set(lines))) + "\n")
        result.previews = write_previews(chart, work / "preview")
    if tab is not None:
        chart.tab = TabStaves(chart, tab, angles, DPI / 72)
        result.lost, result.empty = chart.tab.lost, chart.tab.empty(chart)
    if sheet.fill:
        chart.detail, chart.zoom = _detail(doc, angles), DETAIL
    pages = chart.render(sheet=sheet)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".part")
    _save(pages, tmp, sheet.ppi, lossless=sheet.fill)
    tmp.replace(dst)
    result.pages = len(pages)
    return result


def write_previews(chart: Chart, folder: Path) -> list[Path]:
    """Page images marked with system (page.system), staff (k) and bar (b) numbers."""
    folder.mkdir(parents=True, exist_ok=True)
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial Bold.ttf", 26)
    except OSError:
        font = ImageFont.load_default(26)
    out = []
    for p, im in chart.images.items():
        im = im.copy()
        d = ImageDraw.Draw(im)
        for s, sy in enumerate(chart.systems[p]):
            st = sy.staves
            green, purple, blue = (0, 160, 0), (200, 0, 200), (0, 120, 255)
            d.rectangle([sy.x0 - 6, st[0].top - 4, sy.x1 + 6, st[-1].bot + 4], outline=green, width=3)
            d.text((4, st[0].top), f"{p}.{s}", fill=green, font=font)
            for k, t in enumerate(st):
                d.text((sy.x0 - 34, t.top - 4), str(k), fill=purple, font=font)
            for b in sy.bars:
                d.line([b[0], st[0].top - 25, b[0], st[-1].bot + 25], fill=blue, width=3)
            edges = [sy.x0] + [b[1] for b in sy.bars]
            for k in range(chart.nbars(p, s)):
                d.rectangle([edges[k] + 6, st[0].top - 30, edges[k] + 50, st[0].top - 4], fill="white")
                d.text((edges[k] + 8, st[0].top - 30), f"b{k}", fill=blue, font=font)
        path = folder / f"p{p}.png"
        im.thumbnail((1100, 1430))
        im.save(path)
        out.append(path)
    return out
