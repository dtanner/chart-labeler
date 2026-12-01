"""Drafting the play order of real scores: OpenScore Lieder songs (CC0) with repeats,
endings, D.S., D.C. and Fine, rendered by MuseScore 4.

Each fixture holds the order the song's measures are played in, from its MusicXML, and
where each measure is printed; bench/make_fixtures.py writes them. The drafted order is
compared bar by bar with that order.
"""

import json
from pathlib import Path

import pymupdf
import pytest

from chart_labeler.linear import linearize, render_pages
from chart_labeler.linear.compose import DPI, Chart, Segment
from chart_labeler.linear.draft import Bars, _bar_at, draft, page_text
from chart_labeler.linear.spec import Spec, parse
from chart_labeler.vector import repeat_signs

FIXTURES = Path(__file__).parent / "fixtures"
SONGS = ["lc6987889", "lc6177271", "lc5001870", "lc5133353", "lc5002130"]


def drafted(song):
    doc = pymupdf.open(FIXTURES / f"{song}.pdf")
    chart = Chart(render_pages(doc), Spec(scan=False), False)
    return chart, draft(chart, song, lines_by_page=page_text(chart, doc), repeats_by_page=repeat_signs(doc))


def collapse(seq):
    return [x for i, x in enumerate(seq) if i == 0 or x != seq[i - 1]]


def true_bars(chart, key):
    """The song's true order as bars of the chart, from where each measure is printed."""
    bars = Bars.of(chart)
    k = DPI / 72

    def bar_of(i):
        p, x0, y0, x1, y1 = key["measures"][i]
        for s, sy in enumerate(chart.systems.get(p, [])):
            if sy.staves[0].top < y1 * k and sy.staves[-1].bot > y0 * k:
                return bars.first[(p, s)] + _bar_at(chart, p, s, (x0 + x1) / 2 * k)
        raise AssertionError(f"measure {i} is not on a detected system")

    return [bar_of(i) for i in key["order"]]


def played_bars(chart, spec_text):
    played = Chart(chart.images, parse(spec_text), False)
    bars = Bars.of(played)
    out = []
    for it in played.items:
        if isinstance(it, Segment):
            last = played.nbars(it.page, it.system) - 1 if it.last_bar is None else it.last_bar
            out += [bars.at(it.page, it.system, b) for b in range(it.first_bar or 0, last + 1)]
    return out


@pytest.mark.parametrize("song", SONGS)
def test_the_play_order_is_drafted_from_the_printed_marks(song):
    key = json.loads((FIXTURES / f"{song}.json").read_text())
    chart, d = drafted(song)
    want = collapse(true_bars(chart, key))
    got = collapse([b for b in played_bars(chart, d.spec) if b in set(want)])
    assert got == want, f"{key['tests']}\n{d.spec}"
    assert not d.notes


def test_fine_and_jump_words_are_placed_at_the_barline_they_overhang():
    # "Fine" ends a little past the barline of the bar it closes.
    chart, d = drafted("lc6987889")
    fine = [m for m in d.marks if m.kind == "fine"]
    assert [Bars.of(chart).places[m.bar] for m in fine] == [(1, 0, 1)]


def test_al_fine_on_its_own_line_is_not_a_fine():
    _, d = drafted("lc5133353")
    assert [m.kind for m in d.marks] == ["dc"]


def test_a_song_with_endings_and_a_dc_is_written_out(tmp_path):
    out = tmp_path / "linear.pdf"
    result = linearize(FIXTURES / "lc6987889.pdf", out, None, "L'omnibus automobile", tmp_path / "work")
    assert out.exists() and result.pages >= 1
    assert result.jumps == ["Repeat — 2nd time", "2nd ending", "D.C. — back to the beginning"]
    assert not result.notes


@pytest.mark.parametrize("song", SONGS)
def test_staves_and_barlines_come_from_the_drawing(song):
    # Every measure lies in one detected system, and every barline found is where a
    # measure ends (a measure may end without a printed barline).
    key = json.loads((FIXTURES / f"{song}.json").read_text())
    images = render_pages(pymupdf.open(FIXTURES / f"{song}.pdf"))
    assert all(images[p].info.get("systems") for p in {m[0] for m in key["measures"]})
    chart = Chart(images, Spec(scan=False), False)
    k = DPI / 72
    ends = {}
    for p, x0, y0, x1, y1 in key["measures"]:
        systems = [s for s, sy in enumerate(chart.systems[p])
                   if sy.staves[0].top < y1 * k and sy.staves[-1].bot > y0 * k]
        assert len(systems) == 1
        ends.setdefault((p, systems[0]), []).append(x1 * k)
    for (p, s), xs in ends.items():
        for a, b in chart.systems[p][s].bars:
            assert min(abs((a + b) / 2 - x) for x in xs) < 15
