"""Reading note names from a PDF's music font (chart_labeler.vector).

The fixtures are pages of OpenScore Lieder scores (CC0) rendered by MuseScore 4,
with the notes their MusicXML says are there; bench/make_fixtures.py writes them.
"""

import json
from pathlib import Path

import pymupdf
import pytest

from chart_labeler.vector import Glyph, Staff, _columns, _rejoin_chords, has_music_font, read_document, repeat_signs

FIXTURES = Path(__file__).parent / "fixtures"
PAGES = ["lc4945807-p1", "lc6910703-p1", "lc6421659-p1", "lc6162644-p1"]


def read(name, all_voices=False):
    return read_document(pymupdf.open(FIXTURES / f"{name}.pdf"), all_voices)[0]


def answer(name):
    return json.loads((FIXTURES / f"{name}.json").read_text())


def near(label, note, space):
    return abs(label.x - note["x"]) < 2 * space and abs(label.staff_bottom - note["staff_bottom"]) < 3 * space


@pytest.mark.parametrize("name", PAGES)
def test_every_bass_note_is_named_as_printed(name):
    key = answer(name)
    labels = read(name)
    space = key["space"]
    for note in key["notes"]:
        found = [l for l in labels if near(l, note, space)]
        if note["optional"]:
            continue  # sounds over a held lower note: may be left out
        assert [l.text for l in found] == [note["name"]], note
    for label in labels:  # nothing labelled that is not a bass note
        assert any(near(label, n, space) and label.text == n["name"] for n in key["notes"]), label
    assert all(l.verified for l in labels)


def test_notes_over_a_held_bass_note_are_left_out_unless_all_voices():
    key = answer("lc6421659-p1")
    held = [n for n in key["notes"] if n["optional"]]
    assert held
    space = key["space"]
    assert not any(near(l, n, space) for l in read("lc6421659-p1") for n in held)
    every = read("lc6421659-p1", all_voices=True)
    assert all(any(near(l, n, space) and l.text == n["name"] for l in every) for n in held)


def test_a_flat_tied_over_the_barline_keeps_its_flat():
    labels = read("lc4945807-p1")
    tied = [l for l in labels if abs(l.x - 418) < 3 and abs(l.staff_bottom - 410) < 3]
    assert [l.text for l in tied] == ["Eb"]


def test_repeat_signs_are_read_from_the_dots_beside_the_barline():
    signs = repeat_signs(pymupdf.open(FIXTURES / "lc6162644-p1.pdf"))
    assert {(kind, round(x)) for kind, x, _ in signs[1]} == {("start", 219)}
    assert len(signs[1]) == 3  # one per staff


def test_a_pdf_without_a_music_font_is_left_to_the_recognition(tmp_path):
    doc = pymupdf.open()
    page = doc.new_page()
    for k in range(5):
        page.draw_line((50, 100 + 8 * k), (550, 100 + 8 * k))
    page.insert_text((60, 90), "Not music, only words")
    assert not has_music_font(doc)
    assert read_document(doc) is None
    assert repeat_signs(doc) == {}


def head(x, y, code=0xE0A4):
    return Glyph(code, x, x + 5, y, 16)


def test_a_second_is_one_chord_and_the_next_beat_is_not():
    sp = 4.0
    # A chord with a second: one head pushed a head's width right of the other.
    chord = [head(100, 200), head(105, 198)]
    later = [head(115, 200)]
    columns = _columns(chord + later, sp)
    assert [len(c) for c in columns] == [2, 1]


def test_a_unison_of_two_voices_with_different_heads_is_one_chord():
    sp = 4.0
    black, half = head(100, 200), head(111, 200, 0xE0A3)
    stems = {id(black): "up", id(half): "down"}
    assert len(_columns([black, half], sp, lambda g: stems[id(g)])) == 1
    # The same pitch struck again in one voice is two notes.
    assert len(_columns([black, half], sp, lambda g: "down")) == 2


def test_a_low_chord_note_near_the_staff_below_stays_with_its_chord():
    treble = Staff([100, 105, 110, 115, 120], 0, 200)
    bass = Staff([145, 150, 155, 160, 165], 0, 200)
    chord, low = Glyph(0xE0A4, 50, 55, 118, 20), Glyph(0xE0A4, 50, 55, 134, 20)
    own, high = Glyph(0xE0A4, 90, 95, 150, 20), Glyph(0xE0A4, 90, 95, 137, 20)  # a chord of the lower staff
    staves = {0: [chord], 1: [low, own, high]}
    _rejoin_chords([treble, bass], staves, [(55, 100, 134), (95, 120, 150)])
    assert staves == {0: [chord, low], 1: [own, high]}
