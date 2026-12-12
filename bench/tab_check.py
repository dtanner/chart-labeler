"""Compares --tab with the notes and rhythm of the benchmark songs, bar by bar.

    python -I bench/tab_check.py [--scans] [--cached] [--list] [song ...]

--cached skips songs whose pages bench.py has not read yet. Run bench.py build and scans first.
"""

from __future__ import annotations

import argparse
import difflib
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import pymupdf

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parent.parent)]

import bench  # noqa: E402

from chart_labeler.cli import RESOLUTIONS, read_labels  # noqa: E402
from chart_labeler.tab import ALTER, SEMITONES, read_tab  # noqa: E402


def truth(song: Path) -> list[list[tuple]]:
    """Per bar: start, sounding pitch, length and whether it is held over, of each bass note."""
    root = ET.parse(song / "score.musicxml").getroot()
    piano = next(p for p in root.findall("part") if any(s.text == "2" for s in p.iter("staves")))
    bars = []
    for events in bench._part_measures(piano):
        low = [e for e in events if e["staff"] == 2 and e["pitch"] is not None and e["printed"]]
        notes = []
        for start in sorted({e["start"] for e in low}):
            # Two voices can share a notehead; it sounds for the longer of their lengths.
            e = min((e for e in low if e["start"] == start), key=lambda e: (e["pitch"], -e["end"]))
            if any(o["pitch"] < e["pitch"] and o["voice"] != e["voice"] and o["start"] < start < o["end"] for o in low):
                continue
            octave = e["pitch"] // 7
            notes.append([e["start"] / 4, 12 * (octave + 1) + SEMITONES[e["name"][0]] + ALTER[e["name"][1:]],
                          e["end"] / 4, e["held"]])
        for a, b in zip(notes, notes[1:]):
            a[2] = min(a[2], b[0])
        bars.append([(s, p, end - s, held) for s, p, end, held in notes])
    return bars


class NotRead(Exception):
    pass


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("songs", nargs="*")
    parser.add_argument("--scans", action="store_true")
    parser.add_argument("--cached", action="store_true")
    parser.add_argument("--list", action="store_true", help="print every bar that differs")
    args = parser.parse_args()

    if args.cached:
        import chart_labeler.omr

        def refuse(*_):
            raise NotRead
        chart_labeler.omr.read_staffs = refuse

    columns = ("bars", "pitches ok", "starts ok", "all ok", "wrong,marked", "WRONG,SILENT", "marked,fine")
    variant = "scan" if args.scans else "score"
    print(f"{variant}.pdf\n{'song':<12}" + "".join(f"{c:>14}" for c in columns))
    total = [0] * len(columns)
    for song in bench._songs():
        if args.songs and song.name not in args.songs:
            continue
        failed, readings = [], []
        doc = pymupdf.open(song / f"{variant}.pdf")
        labels = read_labels(doc, RESOLUTIONS, read=bench._cached_read, warn=failed.append, keep_readings=readings)
        if any("NotRead" in f for f in failed):
            continue
        want = truth(song)
        tab = read_tab(labels, readings)
        got = [[(n.onset, n.sounding, n.length, n.held) for n in b.notes] for b in tab.bars]
        pairs: list[tuple[int | None, int | None]] = []
        key = lambda bars: [tuple(n[:2] for n in b) for b in bars]  # noqa: E731
        for _, i0, i1, j0, j1 in difflib.SequenceMatcher(None, key(want), key(got), autojunk=False).get_opcodes():
            for k in range(max(i1 - i0, j1 - j0)):
                pairs.append((i0 + k if i0 + k < i1 else None, j0 + k if j0 + k < j1 else None))
        counts = [0] * len(columns)
        for i, j in pairs:
            a, b = want[i] if i is not None else None, got[j] if j is not None else None
            counts[0] += i is not None
            marked = j is not None and bool(tab.bars[j].words or any(not n.sure for n in tab.bars[j].notes))
            if a is None or b is None:
                right = False
            else:
                pitches = [n[1] for n in a] == [n[1] for n in b]
                starts = pitches and [n[0] for n in a] == [n[0] for n in b]
                right = a == b
                counts[1] += pitches
                counts[2] += starts
                counts[3] += right
            counts[4] += not right and marked
            counts[5] += not right and not marked
            counts[6] += right and marked
            if args.list and not right:
                show = lambda n: "-" if n is None else " ".join(f"{p}@{s}+{l}{'~' * h}" for s, p, l, h in n)  # noqa: E731
                print(f"  bar {i and i + 1}/{j and j + 1} {'marked' if marked else 'SILENT'}\n    want {show(a)}\n    got  {show(b)}")
        total = [x + y for x, y in zip(total, counts)]
        print(f"{song.name:<12}" + "".join(f"{c:>14}" for c in counts), flush=True)
    print(f"{'TOTAL':<12}" + "".join(f"{c:>14}" for c in total))


if __name__ == "__main__":
    main()
