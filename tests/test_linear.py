"""Linear charts, on synthetic pages: no copyrighted music in the tests."""

import pymupdf
import pytest
from PIL import Image, ImageDraw

from chart_labeler.linear import linearize, looks_scanned, render_pages
from chart_labeler.linear.compose import Chart, Segment
from chart_labeler.linear.layout import detect_page, group_sizes
from chart_labeler.linear.spec import Break, Label, Play, Spec, SpecError, parse

W, H = 1700, 2200  # a letter page at 200 dpi
SP = 12  # staff space
LEFT, RIGHT = 150, 1550
BLACK, RED = (0, 0, 0), (220, 20, 20)


def staff(top):
    return [(LEFT, top + k * SP, RIGHT, top + k * SP + 1, BLACK) for k in range(5)]


def system(tops, bars, lyrics=True, letters=True):
    """A vocal + piano system: staff tops, barline x positions, lyric and red-letter blocks."""
    rects = [r for t in tops for r in staff(t)]
    rects.append((LEFT, tops[0], LEFT + 2, tops[-1] + 4 * SP, BLACK))  # system barline
    for x in bars:
        for t in tops:
            rects.append((x, t, x + 2, t + 4 * SP, BLACK))
    if lyrics:  # words under the vocal staff
        rects += [(x, tops[0] + 4 * SP + 25, x + 40, tops[0] + 4 * SP + 37, BLACK) for x in range(200, 1500, 120)]
    if letters:  # note names under the bass staff
        rects += [(x, tops[-1] + 4 * SP + 18, x + 16, tops[-1] + 4 * SP + 38, RED) for x in range(220, 1500, 150)]
    return rects


PAGE = system([300, 480, 600], [550, 950]) + system([1000, 1180, 1300], [700, 1100])


def draw(rects):
    im = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(im)
    for x0, y0, x1, y1, color in rects:
        d.rectangle([x0, y0, x1, y1], fill=color)
    return im


def pdf(path, pages):
    doc = pymupdf.open()
    k = 72 / 200
    for rects in pages:
        page = doc.new_page(width=W * k, height=H * k)
        for x0, y0, x1, y1, color in rects:
            page.draw_rect(pymupdf.Rect(x0 * k, y0 * k, (x1 + 1) * k, (y1 + 1) * k),
                           color=None, fill=[c / 255 for c in color])
    doc.save(path)
    return path


# ---------------------------------------------------------------- spec


def test_spec_reads_every_kind_of_line():
    spec = parse("""
        // a comment
        title: Song
        scan
        group p2: 3 0 3
        addstaff p5: 370 505
        staves p1: x20-1560 307 447
        bars p4s1: 580 890
        setx p4s2: 150
        keep 4: 1 3
        keep p5s3,p6s1: 0 1
        cut p3s0k0: - 1.75
        2.0-5.0
        # D.S. - back to the sign
        2.1.1-3.2
        3.0.0
        break
        newpage
    """)
    assert spec.title == "Song" and spec.scan is True
    assert [(e.kind, e.page, e.system, e.values) for e in spec.edits] == [
        ("group", 2, None, [3, 0, 3]),
        ("addstaff", 5, None, [370, 505]),
        ("staves", 1, None, [20, 1560, 307, 447]),
        ("bars", 4, 1, [580, 890]),
        ("setx", 4, 2, [150]),
    ]
    assert spec.keep == {4: [1, 3]}
    assert spec.keep_system == {(5, 3): [0, 1], (6, 1): [0, 1]}
    assert spec.cut == {(3, 0, 0): (None, 1.75)}
    assert spec.items == [
        Play((2, 0, None), (5, 0, None), 13),
        Label("D.S. - back to the sign"),
        Play((2, 1, 1), (3, 2, None), 15),
        Play((3, 0, 0), None, 16),
        Break(),
        Break(new_page=True),
    ]


def test_spec_errors_name_the_line():
    with pytest.raises(SpecError, match="line 2"):
        parse("title: x\n2.0 to 3.0\n")
    with pytest.raises(SpecError, match="line 1"):
        parse("group p2: 3 three\n")


# ---------------------------------------------------------------- layout


def test_systems_and_barlines_are_found():
    systems = detect_page(draw(PAGE))
    assert [len(s.staves) for s in systems] == [3, 3]
    assert [s.staves[0].top for s in systems] == [300, 1000]
    assert [[a for a, _ in s.bars] for s in systems] == [[550, 950], [700, 1100]]


def test_unbraced_vocal_staves_join_the_piano_when_the_page_repeats_one_shape():
    # vocal (no brace) | piano treble = piano bass, three times
    assert group_sizes([0.0, 1.0, 0.05, 0.0, 0.9, 0.0, 0.1, 1.0]) == [3, 3, 3]
    # a shorter first system (an intro without the voice)
    assert group_sizes([1.0, 0.0, 0.1, 0.9, 0.0, 0.1, 0.8]) == [2, 3, 3]
    # single-line parts stay single
    assert group_sizes([0.0, 0.1, 0.0]) == [1, 1, 1, 1]
    # fully braced systems need no guessing
    assert group_sizes([1.0, 1.0, 0.0, 1.0, 1.0]) == [3, 3]


def test_grey_staff_lines_of_a_vector_page_and_beams_along_them_are_found():
    # A thin line between two pixel rows is drawn as two grey rows; a beam lying along a
    # line thickens it.
    GREY = (153, 153, 153)
    rects = []
    for top in (300, 480):
        for k in range(5):
            y = top + k * SP
            rects += [(LEFT, y, RIGHT, y, GREY), (LEFT, y + 1, RIGHT, y + 1, GREY)]
        rects.append((LEFT, top, LEFT + 1, top + 4 * SP + 1, GREY))
        rects.append((900, top, 901, top + 4 * SP + 1, GREY))  # a barline
    rects.append((300, 480 + SP - 4, 1400, 480 + SP - 1, BLACK))  # a beam along a line
    # A time signature's digits: ink through the staff's height where their strokes
    # overlap, among columns that are mostly ink.
    WHITE = (255, 255, 255)
    rects.append((1196, 480, 1220, 480 + 4 * SP + 1, BLACK))
    rects += [(x, 480 + k * SP + 4, x + 6, 480 + k * SP + 8, WHITE) for x in (1198, 1211) for k in range(4)]
    im = draw(rects)
    im.info["vector"] = True
    systems = detect_page(im)
    assert [[s.top for s in sy.staves] for sy in systems] == [[300], [480]]
    assert [[a for a, _ in sy.bars] for sy in systems] == [[900], [900]]


def test_a_page_rendered_from_vector_drawing_is_marked(tmp_path):
    doc = pymupdf.open(pdf(tmp_path / "a.pdf", [PAGE]))
    assert render_pages(doc)[1].info["vector"]


def test_a_clean_digital_page_is_not_taken_for_a_scan(tmp_path):
    doc = pymupdf.open(pdf(tmp_path / "a.pdf", [PAGE]))
    assert not looks_scanned(doc, render_pages(doc))


# ---------------------------------------------------------------- composing


def chart(spec_text="", pages=(PAGE,)):
    return Chart({n: draw(p) for n, p in enumerate(pages, start=1)}, parse(spec_text), scan=False)


def test_play_ranges_unroll_across_systems_and_pages():
    c = chart("1.1.1-2.0.0\n# back\n1.0.2\n", pages=(PAGE, PAGE))
    assert c.items == [
        Segment(1, 1, 1, None),
        Segment(2, 0, None, 0),
        Label("back"),
        Segment(1, 0, 2, 2),
    ]


def test_spec_mistakes_are_reported_with_their_line():
    with pytest.raises(SpecError, match="line 1: system 1.0 has bars 0 to 2, not 3"):
        chart("1.0.3\n")
    with pytest.raises(SpecError, match="line 2: there is no system 1.5"):
        chart("1.0\n1.5\n")
    with pytest.raises(SpecError, match="comes before"):
        chart("1.1-1.0\n")


def test_bands_keep_vocal_with_lyrics_and_bass_with_letters_and_drop_the_treble():
    c = chart()
    (v0, v1, _), (b0, b1, _) = c.bands(1, 0)
    lyrics_bottom = 300 + 4 * SP + 37
    letters_bottom = 600 + 4 * SP + 38
    assert v0 < 300 and lyrics_bottom < v1 < 480  # vocal staff and its words, no treble staff
    assert 480 + 4 * SP < b0 < 600 and letters_bottom < b1  # bass staff and its letters
    # The next system's band starts where this one ends: no strip shows twice.
    assert c.bands(1, 1)[0][0] >= b1


def test_bars_crop_at_the_barlines():
    c = chart()
    whole = c.xspan(Segment(1, 0, None, None))
    middle = c.xspan(Segment(1, 0, 1, 1))
    assert whole[0] < LEFT and whole[1] > RIGHT
    assert 540 < middle[0] < 550 and 952 < middle[1] < 962


def test_render_lays_out_labels_and_rows():
    c = chart("title: Song\n1.0-1.1\n# Coda\n1.0.0\n")
    pages = c.render()
    assert len(pages) == 1 and pages[0].size == (W, H)
    blue = [(x, y) for x in range(80, 400, 2) for y in range(0, H, 2) if pages[0].getpixel((x, y)) == (20, 80, 200)]
    assert blue, "the label row is drawn in blue"


# ---------------------------------------------------------------- end to end


def test_linearize_without_a_spec_drafts_the_order(tmp_path):
    src = pdf(tmp_path / "song.pdf", [PAGE, PAGE])
    result = linearize(src, tmp_path / "out" / "song.pdf", None, "Song", tmp_path / "work")
    assert not result.scan and result.jumps == []  # nothing on these pages jumps
    assert pymupdf.open(tmp_path / "out" / "song.pdf").page_count == result.pages
    assert parse(result.draft_spec.read_text()).items == [Play((1, 0, None), (2, 1, None), 3)]
    assert [p.name for p in result.previews] == ["p1.png", "p2.png"]


def test_linearize_follows_a_spec(tmp_path):
    src = pdf(tmp_path / "song.pdf", [PAGE])
    spec = parse("title: Song\n1.0-1.1\n# Repeat\n1.0\n1.1\n")
    result = linearize(src, tmp_path / "song linear.pdf", spec, "ignored", tmp_path / "work")
    assert result.draft_spec is None and result.jumps == []
    assert pymupdf.open(tmp_path / "song linear.pdf").page_count == result.pages >= 1


# ---------------------------------------------------------------- drafting the play order

from chart_labeler.linear.draft import (  # noqa: E402
    CODA, DC, DS, FADE, FINE, REPEAT_END, REPEAT_START, SEGNO, SIGNS, TIMES, TO_CODA, VOLTA,
    Bars, Mark, bracket_marks, find_signs, play, second_part, text_marks,
)


def order(n, marks):
    notes = []
    steps = play(n, marks, notes)
    return [(s.label, s.bar) if s.label else s.bar for s in steps], notes


def test_a_repeat_goes_back_to_its_start_once():
    got, _ = order(6, [Mark(REPEAT_START, 2), Mark(REPEAT_END, 4)])
    assert got == [0, 1, 2, 3, 4, ("Repeat — 2nd time", 2), 3, 4, 5]


def test_endings_are_taken_in_turn():
    marks = [Mark(REPEAT_END, 2), Mark(VOLTA, 2, 1, end=2), Mark(VOLTA, 3, 2, end=3)]
    got, _ = order(5, marks)
    assert got == [0, 1, 2, ("Repeat — 2nd time", 0), 1, ("2nd ending", 3), 4]


def test_a_repeat_can_be_played_more_times():
    got, _ = order(3, [Mark(REPEAT_END, 1), Mark(TIMES, 0, 3)])
    assert got == [0, 1, ("Repeat — 2nd time", 0), 1, ("Repeat — 3rd time", 0), 1, 2]
    got, _ = order(3, [Mark(REPEAT_START, 1), Mark(REPEAT_END, 2), Mark(FADE, 1)])
    assert got == [0, 1, 2, ("Repeat and fade — 2nd time", 1), 2]


def test_ds_al_coda():
    marks = [Mark(SEGNO, 2), Mark(TO_CODA, 3), Mark(DS, 5, "coda"), Mark(CODA, 6)]
    got, _ = order(8, marks)
    assert got == [0, 1, 2, 3, 4, 5, ("D.S. — back to the sign", 2), 3, ("Coda", 6), 7]


def test_dc_al_fine():
    got, _ = order(5, [Mark(FINE, 1), Mark(DC, 3, "fine")])
    assert got == [0, 1, 2, 3, ("D.C. — back to the beginning", 0), 1]


def test_after_a_ds_a_repeat_already_played_is_not_taken_again():
    marks = [Mark(SEGNO, 0), Mark(REPEAT_END, 1), Mark(DS, 3)]
    got, _ = order(5, marks)
    assert got == [0, 1, ("Repeat — 2nd time", 0), 1, 2, 3, ("D.S. — back to the sign", 0), 1, 2, 3, 4]


def test_a_jump_whose_target_is_missing_is_reported_and_not_followed():
    got, notes = order(4, [Mark(DS, 2)])
    assert got == [0, 1, 2, 3]
    assert notes == ["found D.S. but not the sign it goes back to; played straight on"]


def test_jump_words_are_read_from_the_text_layer():
    c = chart()
    bars = Bars.of(c)
    lines = {1: [
        ("D.S. al Coda", (1400, 1000 - 60, 1540, 1000 - 40)),  # above system 1, last bar
        ("To Coda", (820, 300 - 60, 940, 300 - 40)),  # above system 0, bar 1
        ("Instrumental solo on D.S.", (200, 300 - 60, 500, 300 - 40)),  # a remark, not a jump
        ("Play 3 times", (720, 1000 - 60, 900, 1000 - 40)),
    ]}
    got = {(m.kind, m.bar, m.value) for m in text_marks(c, bars, lines)}
    assert got == {(DS, 5, "coda"), (TO_CODA, 1, None), (TIMES, 4, 3)}


def test_jump_words_belong_to_the_barline_they_run_past_and_may_be_spelled_out():
    c = chart()
    bars = Bars.of(c)
    lines = {1: [
        ("Fine", (520, 300 - 60, 565, 300 - 40)),  # ends just past the barline at 550: bar 0
        ("Dal Segno.", (1400, 1000 - 60, 1540, 1000 - 40)),
        ("Da Capo", (600, 1000 - 60, 690, 1000 - 40)),
        ("al Fine.", (600, 1000 - 35, 690, 1000 - 15)),  # names the Fine, is not one
    ]}
    got = {(m.kind, m.bar) for m in text_marks(c, bars, lines)}
    assert got == {(FINE, 0), (DS, 5), (DC, 3)}


def test_a_page_that_repeats_the_title_above_its_music_is_a_separate_part():
    c = chart(pages=(PAGE, PAGE, PAGE))
    title = ("Song of Songs", (600, 100, 1100, 150))
    lyric = ("Song of Songs", (600, 440, 1100, 470))  # sung between the staves
    assert second_part(c, {1: [title], 2: [], 3: [title]}) == 3
    assert second_part(c, {1: [title], 2: [], 3: [lyric]}) is None


def test_ending_brackets_are_found_above_the_staff():
    y = 300 - 50
    bracket1 = [(552, y, 940, y + 2, BLACK), (552, y, 554, y + 30, BLACK)]  # bar 1, hooked
    bracket2 = [(955, y, 1500, y + 2, BLACK), (955, y, 957, y + 30, BLACK)]  # bar 2
    c = chart(pages=(PAGE + bracket1 + bracket2,))
    got = [(m.kind, m.bar, m.end) for m in bracket_marks(c, Bars.of(c))]
    assert got == [(VOLTA, 1, 1), (VOLTA, 2, 2)]


def test_a_segno_is_found_by_its_shape():
    sign = Image.open(sorted(SIGNS.glob("segno-*.png"))[0]).convert("L")
    sign = sign.resize((round(sign.width * 42 / sign.height), 42))
    im = draw(PAGE)
    im.paste(Image.merge("RGB", [sign] * 3), (690, 1000 - 70))
    c = Chart({1: im}, parse(""), scan=False)
    hits = [(p, s, round(x)) for p, s, x, _, score in find_signs(c, "segno") if score > 0.62]
    assert len(hits) == 1 and hits[0][:2] == (1, 1) and 690 < hits[0][2] < 740


# ---------------------------------------------------------------- crop checks

from chart_labeler.linear.check import fix, letter_issues, lyric_issues, overlap_issues  # noqa: E402

# The lyric blocks of PAGE's first system, as words (they are 25..37 px under the vocal staff).
WORDS = {1: [("singing", (200, 300 + 4 * SP + 20, 240, 300 + 4 * SP + 42))]}


def test_a_cut_off_lyric_is_found_and_fixed():
    c = chart("cut p1s0k0: - 0.3\n1.0\n")
    [issue] = lyric_issues(c, c.items, WORDS)
    assert (issue.kind, issue.page, issue.system, issue.staff) == ("lyrics", 1, 0, 0)
    assert issue.fix[0] is None and issue.fix[1] == pytest.approx((300 + 4 * SP + 37 + 1 + 4 - 348) / 48, abs=0.05)
    fixed, left = fix(c, WORDS)
    assert fixed and not left
    assert c.bands(1, 0)[0][1] >= 300 + 4 * SP + 38


def test_text_that_is_not_lyrics_is_ignored():
    c = chart("cut p1s0k0: - 0.3\n1.0\n")
    words = {1: [(w, WORDS[1][0][1]) for w in ("cresc.", "Cmaj7", "Bb", "3")]}
    assert lyric_issues(c, c.items, words) == []


def test_clipped_note_names_are_found_and_fixed():
    c = chart("cut p1s0k2: - 0.2\n1.0\n")
    [issue] = letter_issues(c, c.items)
    assert (issue.kind, issue.staff) == ("letters", 2)
    fix(c, {})
    assert letter_issues(c, c.items) == []


def test_overlapping_lines_are_separated():
    c = chart("cut p1s1k0: -7 -\n1.0-1.1\n")  # the second line's top reaching up into the first
    [issue] = overlap_issues(c, c.items)
    assert (issue.system, issue.fix[1]) == (1, None)
    fix(c, {})
    assert c.bands(1, 1)[0][0] >= c.bands(1, 0)[-1][1]


def test_a_fix_may_not_reach_into_a_dropped_staff():
    # Lyrics that run down into the piano's treble staff cannot be kept.
    c = chart("cut p1s0k0: - 0.3\n1.0\n")
    deep = {1: [("singing", (200, 436, 240, 476))]}
    ImageDraw.Draw(c.images[1]).rectangle([200, 440, 240, 472], fill=BLACK)
    [issue] = lyric_issues(c, c.items, deep)
    assert issue.fix is None and issue.spec_line() is None
