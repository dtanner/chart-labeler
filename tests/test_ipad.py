import pymupdf
import pytest

from chart_labeler.cli import _jobs
from chart_labeler.ipad import PPI, PORTRAIT, Strip, arrange, fit
from chart_labeler.linear import linearize, parse
from chart_labeler.linear.compose import give_way, screen_sheet

RED = (0.85, 0.05, 0.05)
FOOTER = "Authorized for use by: Somebody"


def chart(path, pages=1):
    """Letter pages with three piano systems, a title, note names and a wide footer."""
    doc = pymupdf.open()
    for n in range(pages):
        page = doc.new_page(width=612, height=792)
        page.insert_text((250, 60), "Title", fontsize=20)
        for s in range(3):
            top = 120 + 190 * s
            for staff in (top, top + 60):
                for k in range(5):
                    page.draw_line((80, staff + 5 * k), (530, staff + 5 * k), width=0.7)
            for x in (80, 300, 530):
                page.draw_line((x, top), (x, top + 80), width=1)
            page.insert_text((200, top - 12), f"chord{n}{s}", fontsize=9)
            page.insert_text((100, top + 100), "G", fontsize=10, color=RED)
        page.insert_text((15, 780), "Musicnotes", fontsize=9)
        page.insert_text((450, 780), FOOTER, fontsize=9)
    doc[0].add_highlight_annot(pymupdf.Rect(195, 98, 240, 112))
    doc.save(path)
    return path


def visible(page):
    return [w[4] for w in page.get_text("words") if pymupdf.Rect(w[:4]).intersects(page.rect)]


def test_portrait_trims_each_page_to_its_music(tmp_path):
    assert fit(chart(tmp_path / "a.pdf", pages=2), tmp_path / "b.pdf") == 2
    page = pymupdf.open(tmp_path / "b.pdf")[0]
    assert (page.rect.width, page.rect.height) == pytest.approx([v * 72 / PPI for v in PORTRAIT], abs=0.01)
    pix = page.get_pixmap(dpi=100)
    xs = [x for x in range(pix.width) if any(min(pix.pixel(x, y)) < 120 for y in range(0, pix.height))]
    assert xs[0] < 0.05 * pix.width and xs[-1] > 0.95 * pix.width  # the music fills the width
    red = [y for y in range(pix.height) for x in range(0, pix.width // 4)
           if pix.pixel(x, y)[0] > 190 and pix.pixel(x, y)[2] < 60]
    assert red  # the note names are there
    yellow = any(pix.pixel(x, y)[2] < 90 < 200 < pix.pixel(x, y)[1]
                 for x in range(0, pix.width, 2) for y in range(0, pix.height // 2))
    assert yellow  # and so is the highlighter


def test_a_turned_page_comes_out_upright(tmp_path):
    doc = pymupdf.open(chart(tmp_path / "a.pdf"))
    straight, turned = tmp_path / "s.pdf", tmp_path / "t.pdf"
    fit(tmp_path / "a.pdf", straight)
    out = pymupdf.open()
    page = out.new_page(width=792, height=612)
    page.show_pdf_page(page.rect, doc, 0, rotate=90)
    page.set_rotation(90)
    out.save(tmp_path / "r.pdf")
    fit(tmp_path / "r.pdf", turned)
    a, b = (pymupdf.open(f)[0].get_pixmap(dpi=40, colorspace=pymupdf.csGRAY).samples for f in (straight, turned))
    assert sum(abs(x - y) > 120 for x, y in zip(a, b)) < 0.01 * len(a)


def test_a_page_without_music_is_kept_whole(tmp_path):
    doc = pymupdf.open(chart(tmp_path / "a.pdf"))
    doc.new_page(width=612, height=792).insert_text((100, 400), "Lyrics")
    doc.save(tmp_path / "c.pdf")
    assert fit(tmp_path / "c.pdf", tmp_path / "b.pdf") == 2
    assert visible(pymupdf.open(tmp_path / "b.pdf")[1]) == ["Lyrics"]


def test_one_wide_page_does_not_shrink_the_others():
    parts = [Strip(n, pymupdf.Rect(0, 0, w, 500)) for n, w in enumerate((450, 450, 450, 560), start=1)]
    screens = arrange(parts, 455, 651)
    widths = [rect.width for _, rect in screens]
    assert widths == pytest.approx([445] * 4)


def test_the_zoom_gives_way_only_for_fewer_pages():
    assert give_way(1.0, lambda z: 10) == 1.0
    assert give_way(1.0, lambda z: 10 if z > 0.955 else 5) == pytest.approx(0.95)
    assert give_way(1.0, lambda z: 10 if z > 0.85 else 5) == 1.0


def test_linear_chart_on_a_screen(tmp_path):
    src = chart(tmp_path / "a.pdf")
    sheet = screen_sheet(*PORTRAIT, PPI)
    result = linearize(src, tmp_path / "b.pdf", parse("1.0-1.2\n# Again\n1.0\n"), "A long title " * 12,
                       tmp_path / "work", sheet=sheet)
    doc = pymupdf.open(tmp_path / "b.pdf")
    assert doc.page_count == result.pages
    pix = doc[0].get_pixmap(dpi=100)
    xs = [x for x in range(pix.width) if any(max(pix.pixel(x, y)) < 120 for y in range(pix.height // 4, pix.height))]
    assert xs[-1] > 0.88 * pix.width


def test_the_versions_of_a_song_have_different_names(tmp_path):
    a = tmp_path / "song.pdf"
    a.write_bytes(b"")
    assert _jobs([a], None, shape="ipad")[0][1].name == "song (bass notes, ipad).pdf"
    assert _jobs([a], None, linear=True, shape="ipad")[0][1].name == "song (linear, ipad).pdf"

