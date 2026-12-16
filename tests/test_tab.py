import xml.etree.ElementTree as ET
from fractions import Fraction as F

import pytest

from chart_labeler.label import labels_for_staff
from chart_labeler.omr import Notehead, StaffRead, Token
from chart_labeler.tab import Note, _written, choose_frets, read_tab, split, to_musicxml

LENGTHS = {"1": 1, "2": 0.5, "2.": 0.75, "4": 0.25, "8": 0.125, "12": 1 / 12}
STEP = {"C": 0, "D": 1, "E": 2, "F": 3, "G": 4, "A": 5, "B": 6}


def bass_staff(text, grand=True):
    """A staff from words such as "D2:4" (note:length), "r:4", "|" and "time/4"; a trailing
    ( or ) starts or ends a slur. Notes stand 20 points apart on a staff of 5-point spaces."""
    tokens = [Token("clef_F4", ".", ".", "lower", (10, 100))]
    heads = []
    x = 40
    for word in text.split():
        if word == "|":
            tokens.append(Token("barline", ".", ".", ".", (x - 10, 100)))
            continue
        if word.startswith("time"):
            tokens.append(Token("timeSignature/" + word[5:], ".", ".", ".", (x - 10, 100)))
            continue
        if word.startswith("repeat"):
            tokens.append(Token(word, ".", ".", ".", (x - 10, 100)))
            continue
        pitch, length = word.split(":")
        slur = "slurStart" if length.endswith("(") else "slurStop" if length.endswith(")") else "_"
        length = length.rstrip("()")
        if pitch == "r":
            tokens.append(Token(f"rest_{length}", "_", "_", "lower", (x, 100), LENGTHS[length]))
        else:
            step = int(pitch[1]) * 7 + STEP[pitch[0]] - 18
            y = 120 - 2.5 * step
            tokens.append(Token(f"note_{length}", pitch, "_", "lower", (x, y), LENGTHS[length], slur))
            heads.append(Notehead(x, y))
        x += 20
    grid = [(float(gx), [100.0, 105.0, 110.0, 115.0, 120.0]) for gx in range(0, x + 20, 20)]
    return StaffRead(grid, grand, False, tokens, heads)


def tab_of(*texts, chart=0, grand=True):
    """The tab from one reading per text; the chart's labels are those of reading `chart`."""
    staffs = [bass_staff(t, grand) for t in texts]
    return read_tab([labels_for_staff(staffs[chart]).labels], [[[s]] for s in staffs])


def shown(tab):
    return [[(n.name, n.onset, n.length) for n in b.notes] for b in tab.bars]


def test_bars_notes_and_rests():
    tab = tab_of("time/4 D2:2 A2:4 r:4 | G2:1")
    assert shown(tab) == [[("D", 0, F(1, 2)), ("A", F(1, 2), F(1, 4))], [("G", 0, 1)]]
    assert not tab.doubtful and not tab.missing


def test_a_bar_is_taken_from_the_reading_that_adds_up():
    wrong = "time/4 D2:2 A2:2 | G2:4 A2:8 B2:4 C3:4 | D2:1"
    right = "time/4 D2:2 A2:2 | G2:4 A2:4 B2:4 C3:4 | D2:1"
    tab = tab_of(wrong, right, right)
    assert [n[1] for n in shown(tab)[1]] == [0, F(1, 4), F(1, 2), F(3, 4)]
    assert not tab.doubtful


def test_a_bar_that_never_adds_up_is_marked():
    assert tab_of("time/4 D2:1 | G2:4 A2:4 B2:4 C3:8 | D2:1 | D2:1").doubtful == [2]


def test_an_upbeat_is_not_marked():
    assert tab_of("time/4 D2:4 | G2:1 | D2:1").doubtful == []


def test_one_bar_of_another_time_signature():
    tab = tab_of("time/4 D2:1 | D2:1 | time/4 A2:2 | time/4 D2:1")
    assert tab.doubtful == []
    root = ET.fromstring(to_musicxml(tab, "x"))
    assert [t.findtext("beats") for t in root.iter("time")] == ["4", "2", "4"]


def test_a_whole_rest_fills_a_bar_of_three():
    tab = tab_of("time/4 D2:2. | r:1 | D2:2.")
    assert [b.length for b in tab.bars] == [F(3, 4)] * 3
    assert tab.doubtful == []


def test_a_note_the_rhythm_reading_lacks_is_named():
    tab = tab_of("time/4 D2:4 A2:4 B2:4 G2:4 | D2:1", "time/4 D2:4 A2:4 B2:4 G2:4 | D2:1")
    assert not tab.missing
    staff = bass_staff("time/4 D2:4 A2:4 B2:4 G2:4 | D2:1")
    labels = labels_for_staff(staff).labels
    labels[1].step += 3
    tab = read_tab([labels], [[[staff]]])
    assert [(n.page, n.name) for n in tab.missing] == [(1, "A")]
    assert "missing: A" in tab.bars[0].words


def test_a_tied_note_is_not_plucked_again():
    tab = tab_of("time/4 D2:1( | D2:2) D2:2")
    assert [n.held for n in tab.notes] == [False, True, False]
    root = ET.fromstring(to_musicxml(tab, "x"))
    assert [t.get("type") for t in root.iter("tie")] == ["start", "stop"]
    assert len(list(root.iter("lyric"))) == 2


def test_notes_are_played_where_a_bass_reads_them():
    for grand, sounding in ((True, 43), (False, 31)):
        note = tab_of("time/4 G2:1", grand=grand).notes[0]
        assert (note.midi, note.string, note.fret, note.sounding) == (31, 0, 3, sounding)


def test_notes_below_the_low_e_go_up_an_octave():
    tab = tab_of("time/4 C2:1 | G2:1 | G2:1 | G2:1 | G2:1 | G2:1 | G2:1")
    assert [n.midi for n in tab.notes] == [36] + [31] * 6
    assert tab.raised == 1


def test_a_run_up_from_below_the_low_e_stays_in_one_octave():
    tab = tab_of("time/4 C2:4 D2:4 E2:4 F2:4")
    assert [n.midi for n in tab.notes] == [36, 38, 40, 41]


def test_a_tie_marked_on_the_upper_note_of_the_chord():
    staff = bass_staff("time/4 D2:1 | D2:1")
    for i, slur in ((2, "slurStart"), (4, "slurStop")):
        low = staff.tokens[i]
        upper = Token(low.rhythm, "A2", "_", "lower", low.xy, low.duration, slur)
        staff.tokens[i] = [low, Token("chord", ".", ".", ".", None), upper]
    staff.tokens = [t for x in staff.tokens for t in (x if isinstance(x, list) else [x])]
    tab = read_tab([labels_for_staff(staff).labels], [[[staff]]])
    assert [n.held for n in tab.notes] == [False, True]


def test_repeat_signs():
    tab = tab_of("time/4 D2:1 repeatStart G2:1 | A2:1 repeatEnd D2:1")
    assert [(b.repeat_start, b.repeat_end) for b in tab.bars] == [(0, 0), (1, 0), (0, 1), (0, 0)]


@pytest.mark.parametrize("start, end, sizes", [
    (F(0), F(1), [F(1)]),
    (F(0), F(5, 8), [F(1, 2), F(1, 8)]),
    (F(1, 12), F(1), [F(1, 6), F(3, 4)]),
    (F(1, 6), F(1, 4), [F(1, 12)]),
])
def test_split_gives_lengths_one_symbol_can_show(start, end, sizes):
    assert split(start, end) == sizes


def test_every_bar_of_the_file_is_full():
    tab = tab_of("time/4 D2:12 r:12 A2:12 B2:4 r:2 | G2:8 A2:2 r:4 r:8 | D2:1")
    root = ET.fromstring(to_musicxml(tab, "x"))
    per_bar = 4 * int(root.find(".//divisions").text)
    for measure in root.iter("measure"):
        assert sum(int(d.text) for d in measure.iter("duration")) == per_bar
    marks = [t.get("type") for t in root.iter("tuplet")]
    assert marks == ["start", "stop"]


def test_frets_give_the_pitch_and_the_hand_stays_put():
    notes = [Note(F(0), F(1), "", midi, True) for midi in (33, 35, 37, 38, 40, 42, 44, 45)]  # A major scale
    choose_frets(notes)
    assert all((28, 33, 38, 43)[n.string] + n.fret == n.midi for n in notes)
    used = [n.fret for n in notes if n.fret]
    assert max(used) - min(used) <= 3


def test_an_octave_leap_from_below_the_neck_stays_a_leap():
    # Candy Cane Lane mm. 4-6: a low C, then the C an octave up three times; the low C has to
    # go up an octave, and the notes after it go along so that the leap is still heard.
    line = [("F", 29), ("F", 29), ("F", 41), ("F", 29), ("F", 41), ("F", 29), ("F", 41),
            ("C", 24), ("C", 36), ("C", 36), ("C", 36)] + [("B", 35)] * 4 + [("Bb", 34)] * 4
    notes = [Note(F(0), F(1, 4), name, midi, True) for name, midi in line]
    choose_frets(notes)
    assert [n.midi for n in notes[7:11]] == [36, 48, 48, 48]
    assert all((28, 33, 38, 43)[n.string] + n.fret == n.midi for n in notes)


def test_a_note_above_the_neck_comes_down():
    note = Note(F(0), F(1), "E", 76, True)
    choose_frets([note])
    assert note.midi % 12 == 4 and (28, 33, 38, 43)[note.string] + note.fret == note.midi


def test_a_reading_that_missed_the_clef_change():
    assert _written("G2", "E") == 64  # the bottom line: G in the bass clef, E in the treble clef
    assert _written("E4", "G") == 43
    assert _written("B3", "Bb") == 58
    assert _written("B2", "C") == 48


@pytest.mark.parametrize("options, message", [
    (["--tab", "-o", "x.pdf"], "add --linear for a PDF"),
    (["--tab", "--ipad"], "needs --linear"),
])
def test_options_that_do_not_go_with_tab(monkeypatch, capsys, options, message):
    from chart_labeler import cli

    monkeypatch.setattr("sys.argv", ["chart-labeler", "song.pdf", *options])
    with pytest.raises(SystemExit):
        cli.main()
    assert message in capsys.readouterr().err


def test_output_names():
    from pathlib import Path

    from chart_labeler.cli import _jobs

    src = Path(__file__)
    assert _jobs([src], None, tab=True)[0][1].name == "test_tab (bass tab).musicxml"
    assert _jobs([src], None, linear=True, shape="tab, ipad")[0][1].name == "test_tab (linear, tab, ipad).pdf"
