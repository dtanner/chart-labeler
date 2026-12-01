"""Measures automatic play-order drafting against the hand-written specs.

    python -I bench/linear_draft.py read SOURCES [slug ...]    read every page with homr (slow, cached)
    python -I bench/linear_draft.py score SOURCES [slug ...]   draft a spec per song, compare with bench-data/linear/specs
    python -I bench/linear_draft.py lieder [--homr]            the same for the OpenScore Lieder songs of bench.py
                                                               that have repeats, against their MusicXML; repeat
                                                               signs from the music font, or with --homr from homr;
                                                               --songs=FOLDER scores the songs rendered there instead

SOURCES holds the labelled charts named in bench-data/linear/songs.tsv.
Readings are cached in bench-data/linear/omr/<slug>/p<n>.pkl.
"""

from __future__ import annotations

import csv
import pickle
import sys
import tempfile
from pathlib import Path

import pymupdf

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

DATA = ROOT / "bench-data" / "linear"
OMR = DATA / "omr"
READ_DPI = 150


def songs(only: set[str]):
    for slug, file, title in csv.reader(open(DATA / "songs.tsv"), delimiter="\t"):
        if not only or slug in only:
            yield slug, file, title


def read(sources: Path, only: set[str]) -> None:
    from chart_labeler.linear.compose import DPI
    from chart_labeler.omr import prepare, read_staffs

    prepare()
    for slug, file, _ in songs(only):
        doc = pymupdf.open(sources / file)
        (OMR / slug).mkdir(parents=True, exist_ok=True)
        for number, page in enumerate(doc, start=1):
            out = OMR / slug / f"p{number}.pkl"
            if out.exists():
                continue
            with tempfile.TemporaryDirectory() as tmp:
                path = str(Path(tmp) / "page.png")
                page.get_pixmap(dpi=READ_DPI, alpha=False).save(path)
                try:
                    staffs = read_staffs(path, scale=DPI / READ_DPI)
                except Exception as error:  # a page homr cannot read has no staves for us
                    print(f"{slug} p{number}: {type(error).__name__}: {error}", flush=True)
                    staffs = []
            out.write_bytes(pickle.dumps(staffs))
            print(f"{slug} p{number}: {len(staffs)} staves", flush=True)


def main() -> None:
    command = sys.argv[1]
    sources = Path(sys.argv[2]) if len(sys.argv) > 2 else Path()
    only = {a for a in sys.argv[3:] if not a.startswith("-")}
    if command == "read":
        read(sources, only)
    elif command == "score":
        score(sources, only)
    elif command == "lieder":
        folder = next((Path(a.split("=", 1)[1]) for a in sys.argv if a.startswith("--songs=")), None)
        lieder(homr="--homr" in sys.argv, songs_dir=folder)
    else:
        sys.exit(__doc__)


BUCKET = 60  # px: played stretches are compared in slices this wide


def units(chart, items) -> list[tuple[int, int, int]]:
    """The played music as slices (page, system, slice), in order."""
    from chart_labeler.linear.compose import Segment

    out = []
    for it in items:
        if isinstance(it, Segment):
            xa, xb = chart.xspan(it)
            out += [(it.page, it.system, k) for k in range(xa // BUCKET, xb // BUCKET + 1)
                    if xa <= k * BUCKET + BUCKET // 2 <= xb]
    return out


def distance(a: list, b: list) -> int:
    """Edit distance between two slice sequences."""
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, y in enumerate(b, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y))
        prev = cur
    return prev[-1]


def score(sources: Path, only: set[str]) -> None:
    import pickle

    from chart_labeler.linear import looks_scanned, render_pages
    from chart_labeler.linear.compose import Chart
    from chart_labeler.linear.draft import Bars, draft, page_text
    from chart_labeler.linear.layout import deskew, skew_angle
    from chart_labeler.linear.spec import Spec, parse
    from chart_labeler.vector import has_music_font, repeat_signs

    exact = total = 0
    for slug, file, title in songs(only):
        if not (OMR / slug).exists():
            continue
        ref = parse((DATA / "specs" / f"{slug}.txt").read_text())
        doc = pymupdf.open(sources / file)
        images = render_pages(doc)
        scan = ref.scan if ref.scan is not None else looks_scanned(doc, images)
        angles = {n: skew_angle(im) for n, im in images.items()} if scan else {}
        if scan:
            images = {n: deskew(im, angles[n]) for n, im in images.items()}
        layout = [e for e in ref.edits if e.kind != "bars"]
        base = Spec(scan=scan, edits=layout, keep=ref.keep, keep_system=ref.keep_system)
        # As the program does: a PDF drawn with a music font is not read by homr.
        font = not scan and has_music_font(doc)
        staffs = {} if font else {n: pickle.loads((OMR / slug / f"p{n}.pkl").read_bytes())
                                  for n in images if (OMR / slug / f"p{n}.pkl").exists()}
        dc = Chart(images, base, scan)
        d = draft(dc, title, staffs, angles, page_text(dc, doc), repeat_signs(doc) if font else {})
        places = Bars.of(dc).places
        mine = parse(d.spec)
        mine.edits = layout + mine.edits
        mine.keep, mine.keep_system = ref.keep, ref.keep_system
        try:
            got = units(c := Chart(images, mine, scan), c.items)
        except Exception as error:
            print(f"{slug}: draft did not compose: {error}")
            continue
        want = units(r := Chart(images, ref, scan), r.items)
        dist = distance(got, want)
        total += 1
        ok = dist <= len(want) // 50
        exact += ok
        print(f"{slug:13} {'MATCH' if ok else 'DIFF '} distance {dist} of {len(want)} slices", flush=True)
        if not ok or "-v" in sys.argv:
            marks = ", ".join(f"{m.kind}{'' if m.value is None else ':' + str(m.value)}@"
                              f"{'.'.join(map(str, places[m.bar]))}" for m in d.marks)
            print(f"    marks: {marks}")
            for note in d.notes:
                print(f"    note: {note}")
            if "-v" in sys.argv:
                print(f"    want: {[bars.places[b] for b in want]}")
                print(f"    got:  {[bars.places[b] for b in got]}")
            print("    draft: " + " | ".join(l for l in d.spec.splitlines()[2:] if not l.startswith("bars")))
            print("    spec:  " + " | ".join(l for l in (DATA / "specs" / f"{slug}.txt").read_text().splitlines()
                                       if l and l[0] in "0123456789#"))
    print(f"{exact} of {total} songs drafted in the order of their spec")


# ---------------------------------------------------------------- OpenScore Lieder


def _true_order(xml_path: Path) -> list[int]:
    """Measure indices of the first part in the order they are played, from MusicXML."""
    import xml.etree.ElementTree as ET

    from chart_labeler.linear.draft import (CODA, DC, DS, FINE, REPEAT_END, REPEAT_START, SEGNO, TIMES,
                                            TO_CODA, VOLTA, Mark, play)

    part = ET.parse(xml_path).getroot().find("part")
    marks = []
    measures = part.findall("measure")
    for i, m in enumerate(measures):
        for bl in m.iter("barline"):
            r = bl.find("repeat")
            if r is not None:
                if r.get("direction") == "forward":
                    marks.append(Mark(REPEAT_START, i))
                else:
                    marks.append(Mark(REPEAT_END, i))
                    if r.get("times"):
                        marks.append(Mark(TIMES, i, int(r.get("times"))))
            e = bl.find("ending")
            if e is not None and e.get("type") == "start":
                marks.append(Mark(VOLTA, i, int(e.get("number").split(",")[0])))
            if e is not None and e.get("type") in ("stop", "discontinue"):
                v = next((v for v in reversed(marks) if v.kind == VOLTA), None)
                if v is not None:
                    v.end = i
        for snd in m.iter("sound"):
            if snd.get("segno"):
                marks.append(Mark(SEGNO, i))
            if snd.get("coda"):
                marks.append(Mark(CODA, i))
            if snd.get("tocoda"):
                marks.append(Mark(TO_CODA, i))
            if snd.get("dalsegno"):
                marks.append(Mark(DS, i))
            if snd.get("dacapo") == "yes":
                marks.append(Mark(DC, i))
            if snd.get("fine"):
                marks.append(Mark(FINE, i))
    return [st.bar for st in play(len(measures), marks)]


def _measure_boxes(mpos: Path) -> list[tuple[int, float, float, float, float]]:
    """(page, x0, y0, x1, y1) of each measure, in pixels at the layout's resolution."""
    import xml.etree.ElementTree as ET

    from chart_labeler.linear.compose import DPI

    k = DPI / 72 / 60
    out = []
    for e in ET.parse(mpos).getroot().find("elements"):
        x, y, w, h = (float(e.get(a)) * k for a in ("x", "y", "sx", "sy"))
        out.append((int(e.get("page")) + 1, x, y, x + w, y + h))
    return out


def _collapse(seq: list) -> list:
    return [x for i, x in enumerate(seq) if i == 0 or x != seq[i - 1]]


def lieder(homr: bool = False, songs_dir: Path | None = None) -> None:
    """homr: read the repeat signs by recognition, as for a scan, instead of from the font."""
    import hashlib
    import pickle
    import re

    from chart_labeler.linear import render_pages
    from chart_labeler.linear.compose import DPI, Chart, Segment
    from chart_labeler.linear.draft import Bars, _bar_at, draft, page_text, staves_in_pixels
    from chart_labeler.linear.spec import Spec, parse
    from chart_labeler.omr import prepare, read_staffs
    from chart_labeler.vector import repeat_signs

    songs_dir = songs_dir or ROOT / "bench-data" / "songs"
    cache = ROOT / "bench-data" / "omr-cache"
    ready = False
    good = total = 0
    for song in sorted(songs_dir.iterdir()):
        xml = song / "score.musicxml"
        if not xml.exists() or not re.search(r"<repeat |<ending |<segno|segno=|dalsegno|dacapo", xml.read_text()):
            continue
        doc = pymupdf.open(song / "score.pdf")
        images = render_pages(doc)
        staves = {}
        with tempfile.TemporaryDirectory() as tmp:
            if not homr:  # as the program does, read the music font instead
                doc_pages = []
            else:
                doc_pages = list(enumerate(doc, start=1))
            for n, page in doc_pages:
                path = str(Path(tmp) / f"page-{n}.png")
                page.get_pixmap(dpi=200, alpha=False).save(path)
                scale = 72 / 200
                digest = hashlib.sha1(Path(path).read_bytes() + repr(scale).encode() + b"v2").hexdigest()
                stored = cache / f"{digest}.pkl"
                if stored.exists():
                    staves[n] = pickle.loads(stored.read_bytes())
                else:
                    if not ready:
                        prepare()
                        ready = True
                    staves[n] = read_staffs(path, scale)
                    stored.write_bytes(pickle.dumps(staves[n]))
        chart = Chart(images, Spec(scan=False), False)
        d = draft(chart, song.name, staves_in_pixels(staves), {}, page_text(chart, doc),
                  {} if homr else repeat_signs(doc))
        bars = Bars.of(chart)
        boxes = _measure_boxes(song / "score.mpos")

        def bar_of(i):
            p, x0, y0, x1, y1 = boxes[i]
            for s, sy in enumerate(chart.systems.get(p, [])):
                if sy.staves[0].top < y1 and sy.staves[-1].bot > y0:
                    return bars.first[(p, s)] + _bar_at(chart, p, s, (x0 + x1) / 2)
            return None

        want = [b for b in (bar_of(i) for i in _true_order(xml)) if b is not None]
        mapped = set(want)
        drafted = Chart(images, parse(d.spec), False)
        dbars = Bars.of(drafted)
        got = []
        for it in drafted.items:
            if isinstance(it, Segment):
                last = drafted.nbars(it.page, it.system) - 1 if it.last_bar is None else it.last_bar
                got += [dbars.at(it.page, it.system, b) for b in range(it.first_bar or 0, last + 1)]
        got = [b for b in got if b in mapped]
        want, got = _collapse(want), _collapse(got)
        dist = distance(got, want)
        total += 1
        good += dist == 0
        print(f"{song.name}: {'MATCH' if dist == 0 else 'DIFF '} distance {dist} of {len(want)} bars", flush=True)
        if dist:
            print(f"    marks: {', '.join(f'{m.kind}@{bars.places[m.bar]}' for m in d.marks)}")
            for note in d.notes:
                print(f"    note: {note}")
            if "-v" in sys.argv:
                print(f"    want: {[bars.places[b] for b in want]}")
                print(f"    got:  {[bars.places[b] for b in got]}")
            print("    draft: " + " | ".join(l for l in d.spec.splitlines()[2:] if not l.startswith("bars")))
    print(f"{good} of {total} songs drafted in their true order")


if __name__ == "__main__":
    main()
