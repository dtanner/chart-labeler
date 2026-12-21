from fractions import Fraction as F

import pymupdf
import pytest

from chart_labeler.chords import chord_tab, inversions, parse, place, read_chords, simple_tab
from chart_labeler.tab import Bar, Note, Tab


@pytest.mark.parametrize("text, expected", [
    ("C", ("C", "C")), ("Am7", ("A", "A")), ("Bb6/F", ("Bb", "F")), ("F♯m7♭5", ("F#", "F#")),
    ("Cmaj7(add9)/E", ("C", "E")), ("Gsus4", ("G", "G")), ("Ddim7(9)", ("D", "D")), ("A13", ("A", "A")),
])
def test_chord_names_give_their_root_and_bass(text, expected):
    assert parse(text) == expected


@pytest.mark.parametrize("text", ["And", "Chorus", "Bless", "Christ-", "Ab-ra", "a", "Dad"])
def test_words_are_not_chords(text):
    assert parse(text) is None


def note(name, midi, onset, x, y=300.0, length=F(1, 4)):
    return Note(onset, length, name, midi, True, page=1, x=x, y=y, head=y)


def two_bars() -> Tab:
    """Two bars of 4/4 on one line, barline at x=300; the piano plays C E G C, then E (a C chord over its 3rd) on 1 and 3."""
    first = Bar([note("C", 36, F(0), 110), note("E", 40, F(1, 4), 160), note("G", 43, F(1, 2), 210),
                 note("C", 36, F(3, 4), 260)], length=F(1), new_line=True, page=1, end_x=300)
    second = Bar([note("E", 40, F(0), 320, length=F(1, 2)), note("F", 41, F(1, 2), 420, length=F(1, 2))],
                 length=F(1), page=1, end_x=520)
    return Tab([first, second], printed=first.notes + second.notes)


def pdf_with(words: list[tuple[float, float, str]]) -> pymupdf.Document:
    doc = pymupdf.open()
    page = doc.new_page(width=612, height=792)
    for x, y, text in words:
        page.insert_text((x, y), text, fontsize=10)
    return doc


def test_chord_names_are_read_from_lines_of_their_own():
    doc = pdf_with([(108, 200, "C"), (208, 200, "G7/B"), (318, 200, "C"), (418, 200, "F"),
                    (108, 260, "A"), (150, 260, "long"), (200, 260, "time"), (250, 260, "ago")])  # a lyric "A"
    chords = read_chords(doc)
    assert [c.name for c in chords] == ["C", "G7/B", "C", "F"]
    assert chords[1].bass == "B" and chords[1].inverted


def test_chords_find_their_bar_and_beat():
    doc = pdf_with([(108, 200, "C"), (208, 200, "G7"), (318, 200, "C"), (418, 200, "F")])
    placed = place(two_bars(), read_chords(doc))
    assert [(c.name, bar, onset) for c, bar, onset in placed] == [("C", 0, 0), ("G7", 0, F(1, 2)), ("C", 1, 0),
                                                                  ("F", 1, F(1, 2))]


def test_a_bass_note_off_the_chords_bass_is_an_inversion():
    doc = pdf_with([(108, 200, "C"), (208, 200, "G7"), (318, 200, "C"), (418, 200, "F")])
    off, struck = inversions(two_bars(), read_chords(doc))
    assert struck == 4
    assert [(o.bar, o.chord.name, o.note.name) for o in off] == [(2, "C", "E")]  # G7 over G, F over F are fine


def test_a_slash_chord_over_its_bass_is_not_an_inversion():
    doc = pdf_with([(318, 200, "C/E")])
    assert inversions(two_bars(), read_chords(doc)) == ([], 1)


def test_the_chords_tab_plays_each_chords_bass_once_per_bar_low_on_the_neck():
    doc = pdf_with([(108, 200, "C"), (208, 200, "G7/B"), (418, 200, "F")])
    tab = chord_tab(two_bars(), read_chords(doc))
    played = [[(n.name, n.onset, n.length) for n in b.notes] for b in tab.bars]
    # The first bar's G7/B plays its B; the second bar begins on it again, held on from before.
    assert played == [[("C", 0, F(1, 2)), ("B", F(1, 2), F(1, 2))], [("B", 0, F(1, 2)), ("F", F(1, 2), F(1, 2))]]
    assert all(n.fret <= 4 for n in tab.notes)
    assert tab.printed[1].x == pytest.approx(211)


def test_the_simple_line_keeps_each_bars_first_note_and_a_new_chords_bass():
    doc = pdf_with([(108, 200, "C"), (208, 200, "G7"), (318, 200, "C"), (418, 200, "F")])
    tab = simple_tab(two_bars(), read_chords(doc))
    played = [[(n.name, n.onset, n.length) for n in b.notes] for b in tab.bars]
    assert played == [[("C", 0, F(1, 2)), ("G", F(1, 2), F(1, 2))], [("E", 0, F(1, 2)), ("F", F(1, 2), F(1, 2))]]
    assert len(two_bars().notes) == 6  # the chart's own line is left as it was


def test_without_chord_names_the_simple_line_keeps_a_new_note_half_way():
    tab = simple_tab(two_bars(), [])
    assert [[n.name for n in b.notes] for b in tab.bars] == [["C", "G"], ["E", "F"]]
    same = two_bars()
    same.bars[1].notes[1].midi, same.bars[1].notes[1].name = 40, "E"
    assert [n.name for n in simple_tab(same, []).bars[1].notes] == ["E"]
