from dataclasses import replace
from fractions import Fraction as F
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image, ImageDraw

from chart_labeler.linear.compose import Chart, Segment
from chart_labeler.linear.draft import homr_layout, turned
from chart_labeler.linear.layout import Staff, System, deskew
from chart_labeler.linear.spec import parse
from chart_labeler.linear.tabstaff import HEIGHT, TabStaves
from chart_labeler.omr import StaffRead
from chart_labeler.tab import Note, Tab

TOPS = (300, 450, 560, 900, 1050, 1160)  # two systems of voice and piano


def page(tops=TOPS, brace=True):
    im = Image.new("RGB", (1700, 1500), "white")
    d = ImageDraw.Draw(im)
    for top in tops:
        for i in range(5):
            d.line([100, top + 12 * i, 1600, top + 12 * i], fill="black", width=2)
    for first, last in ((tops[0], tops[2]), (tops[3], tops[5])):
        for x in (100, 800, 1600):
            d.line([x, first, x, last + 48], fill="black", width=3)
    return im


def chart(scan=False):
    c = Chart({1: page()}, parse("1.0-1.1"), scan=scan)
    assert [len(s.staves) for s in c.systems[1]] == [3, 3]
    return c


def note(x, y, string=1, fret=3, **more):
    return Note(F(0), F(1, 4), "C", 36, True, string=string, fret=fret, page=1, x=x, y=y, head=y - 18, **more)


def test_a_number_stands_under_its_place_in_the_chart():
    c = chart()
    c.tab = TabStaves(c, Tab([], printed=[note(500, 608)]), {}, 1.0)
    (voice, _), (tab, _) = c.piece(Segment(1, 0, None, None))
    assert tab.height == HEIGHT and tab.width == voice.width
    xa, _ = c.xspan(Segment(1, 0, None, None))
    red = np.asarray(tab).astype(int)
    columns = np.flatnonzero(((red[..., 0] > 180) & (red[..., 1] < 80)).any(0))
    assert abs(columns.mean() + xa - 500) < 4


def test_the_tab_grows_with_a_chart_printed_on_larger_pages():
    c = chart()
    c.tab = TabStaves(c, Tab([], printed=[note(500, 608)]), {}, 1.0)
    for t in c.systems[1][0].staves:
        t.sp = 25.0
    tab, top = c.tab.strip(c, 1, 0, 55, 1608, 1)
    assert tab.height == 2 * HEIGHT and top == 32


def test_notes_go_to_their_own_system_and_the_rest_is_reported():
    c = chart()
    t = TabStaves(c, Tab([], printed=[note(500, 608), note(500, 800)]), {}, 1.0)
    assert list(t.notes) == [(1, 0)]
    assert [n.y for n in t.lost] == [800]
    assert t.empty(c) == [(1, 1)]


def test_chord_names_under_the_bass_staff_above_stay_and_its_notes_go():
    im = page()
    d = ImageDraw.Draw(im)
    d.line([500, 600, 500, 650], fill="black", width=3)  # a stem hanging from the bass staff
    d.arc([900, 600, 1100, 632], 20, 160, fill="black", width=3)  # a tie under it
    d.rectangle([700, 680, 712, 705], fill="black")  # a chord name of the next system
    c = Chart({1: im}, parse("1.0-1.1"), False)
    c.tab = TabStaves(c, Tab([], printed=[]), {}, 1.0)
    clean, top = c.tab.without_bass(c, 1, 1, im, 1, 800)
    assert 670 <= top <= 680
    ink = np.asarray(clean).min(2) < 128
    assert ink[680:705, 700:712].all()
    assert not ink[614:660, 480:520].any() and not ink[614:640, 900:1100].any()


def test_an_accidental_left_of_a_dropped_note_goes_too():
    im = page()
    d = ImageDraw.Draw(im)
    d.rectangle([478, 625, 486, 655], fill="black")  # a natural beside a note under the staff
    d.ellipse([500, 634, 516, 646], fill="black")
    d.rectangle([700, 680, 712, 705], fill="black")  # a chord name
    c = Chart({1: im}, parse("1.0-1.1"), False)
    c.tab = TabStaves(c, Tab([], printed=[replace(note(508, 608), head=640)]), {}, 1.0)
    clean, _ = c.tab.without_bass(c, 1, 1, im, 1, 800)
    ink = np.asarray(clean).min(2) < 128
    assert not ink[614:670, 470:520].any() and ink[680:705, 700:712].all()


def piano_page():
    im = Image.new("RGB", (1700, 800), "white")
    d = ImageDraw.Draw(im)
    for top in (300, 450):
        for i in range(5):
            d.line([100, top + 12 * i, 1600, top + 12 * i], fill="black", width=2)
        d.line([500, top - 5, 500, top + 55], fill="black", width=3)  # stems across each staff
    for x in (100, 800, 1600):
        d.line([x, 300, x, 498], fill="black", width=3)
    return im


def test_a_line_for_piano_alone_keeps_its_upper_staff_over_the_tab():
    c = Chart({1: piano_page()}, parse("1.0"), False)
    assert c.keep_for(1, 0) == [1]
    c.keep_piano = True
    c.tab = TabStaves(c, Tab([], printed=[note(500, 498)]), {}, 1.0)
    (upper, _), (tab, _) = c.piece(Segment(1, 0, None, None))
    assert tab.height == HEIGHT and upper.width == tab.width
    assert (np.asarray(upper).min(2) < 128).any()


def test_stems_across_both_staves_are_not_barlines():
    c = Chart({1: piano_page()}, parse("1.0"), False)
    assert len(c.systems[1][0].bars) == 2
    assert c.nbars(1, 0) == 2


def test_turned_follows_deskew():
    im = Image.new("RGB", (800, 600), "white")
    ImageDraw.Draw(im).ellipse([595, 95, 605, 105], fill="black")
    ys, xs = np.nonzero(np.asarray(deskew(im, 2.0)).min(2) < 128)
    assert turned(600, 100, 2.0, im.size) == pytest.approx((xs.mean(), ys.mean()), abs=1.0)


def read_staff(top, kind, last):
    grid = [(float(x), [top + 12.0 * i for i in range(5)]) for x in range(100, 1601, 100)]
    return StaffRead(grid, kind == "L", kind == "U", last_in_system=last)


def split_chart(sizes, tops=TOPS):
    staves = [Staff(t, t + 48, 100, 1600, 12.0) for t in tops]
    systems, i = [], 0
    for n in sizes:
        systems.append(System(staves[i : i + n]))
        i += n
    return SimpleNamespace(staves={1: staves}, systems={1: systems}, images={1: Image.new("RGB", (1700, 1500))})


HOMR = {1: [read_staff(t, k, k == "L") for t, k in zip(TOPS, "vULvUL")]}


def test_homr_groups_a_scan_whose_braces_were_not_found():
    assert homr_layout(split_chart([1, 1, 2, 2]), HOMR, {}) == ["group p1: 3 3"]


def test_homr_adds_a_staff_the_detection_missed():
    missed = split_chart([2, 1, 2], TOPS[1:])
    assert homr_layout(missed, HOMR, {}) == ["addstaff p1: 300", "group p1: 3 3"]


def test_a_complete_detection_is_left_alone():
    two_voices = {1: [read_staff(t, k, k == "L") for t, k in zip(TOPS, "ULULUL")]}
    assert homr_layout(split_chart([3, 3]), two_voices, {}) == []
