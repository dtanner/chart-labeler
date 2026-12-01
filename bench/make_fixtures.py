"""Writes the test fixtures: pages and songs of OpenScore Lieder scores (CC0) as MuseScore 4
renders them, with the Leland font (SIL Open Font License) embedded.

    python -I bench/make_fixtures.py

* tests/test_vector.py: one page of a score of the benchmark (bench/bench.py build) with
  the bass notes its answer key expects on that page.
* tests/test_linear_lieder.py: whole songs with repeats, endings, D.S., D.C. and Fine, with
  the order their measures are played in (from the MusicXML) and each measure's box on
  the page (from MuseScore's position file), in points.

The songs with jumps are rendered from the Lieder repository in bench-data/lieder, which
must hold their files (git sparse-checkout add <path>); they are kept in bench-data/jumps,
where `bench/linear_draft.py lieder --songs=bench-data/jumps` scores them all.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import pymupdf

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from bench.bench import MSCORE, UNITS_PER_POINT  # noqa: E402
from bench.linear_draft import _true_order  # noqa: E402

SONGS = ROOT / "bench-data" / "songs"
JUMPS = ROOT / "bench-data" / "jumps"
LIEDER = ROOT / "bench-data" / "lieder"
OUT = ROOT / "tests" / "fixtures"
# song, page (from 0), what it tests
PAGES = [
    ("lc4945807", 0, "five flats; a flat tied over the barline"),
    ("lc6910703", 0, "accidentals stacked beside seconds; a natural after flats"),
    ("lc6421659", 0, "whole notes held under moving notes of the other voice"),
    ("lc6162644", 0, "a start-repeat barline"),
]
# song, its file in the Lieder repository, what it tests
SONGS_WITH_JUMPS = [
    ("lc6987889", "scores/Satie,_Erik/_/L’omnibus_automobile/lc6987889.mscx",
     "a repeat with 1st and 2nd endings, then D.C. al Fine; Fine runs past its barline"),
    ("lc6177271", "scores/Kinkel,_Johanna/6_Lieder,_Op.10/3_So_wahr_die_Sonne_scheinet/lc6177271.mscx",
     "a repeat with endings, then D.S. al Fine back to a segno"),
    ("lc5001870", "scores/Reichardt,_Louise/12_Gesänge/04_Vaters_Klage/lc5001870.mscx",
     "a repeat, then 'Dal Segno.' written out in full"),
    ("lc5133353", "scores/Schubert,_Franz/_/Ständchen,_D.889/lc5133353.mscx",
     "'Da Capo' and 'al Fine.' on two lines, with no Fine printed: the whole song twice"),
    ("lc5002130", "scores/Reichardt,_Louise/12_Gesänge/02_Der_Sänger_geht/lc5002130.mscx",
     "a repeat ending at the barline of a D.S.; the last bar is played only after the D.S."),
]


def pages() -> None:
    for song, page, why in PAGES:
        src = pymupdf.open(SONGS / song / "score.pdf")
        doc = pymupdf.open()
        doc.insert_pdf(src, from_page=page, to_page=page)
        doc.set_metadata({"title": f"OpenScore Lieder {song}, page {page + 1} (CC0)"})
        doc.save(OUT / f"{song}-p{page + 1}.pdf", garbage=4, deflate=True)
        key = json.loads((SONGS / song / "key.json").read_text())
        notes = [{"x": round(n["x"], 2), "staff_bottom": round(m["y1"], 2), "name": n["name"],
                  "optional": n["optional"]}
                 for m in key["measures"] if m["page"] == page for n in m["notes"]]
        source = (SONGS / song / "source.txt").read_text().strip()
        (OUT / f"{song}-p{page + 1}.json").write_text(json.dumps(
            {"source": source, "tests": why, "space": round(key["space"], 3), "notes": notes}, indent=1) + "\n")
        print(f"{song} page {page + 1}: {len(notes)} notes")


def render(jobs: list[tuple[str, str]]) -> None:
    todo = []
    for song, source in jobs:
        folder = JUMPS / song
        if (folder / "score.mpos").exists():
            continue
        if not (LIEDER / source).exists():
            sys.exit(f"{source} is not in {LIEDER}: git -C {LIEDER} sparse-checkout add '/{source}'")
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "source.txt").write_text(source + "\n")
        todo.append({"in": str(LIEDER / source),
                     "out": [str(folder / f"score.{ext}") for ext in ("pdf", "musicxml", "mpos")]})
    if todo:
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
            json.dump(todo, f)
        subprocess.run([MSCORE, "-j", f.name], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)


def measures(mpos: Path) -> list[list[float]]:
    """[page (from 1), x0, y0, x1, y1] of each measure, in points."""
    import xml.etree.ElementTree as ET

    out = []
    for e in ET.parse(mpos).getroot().find("elements"):
        x, y, w, h = (float(e.get(a)) / UNITS_PER_POINT for a in ("x", "y", "sx", "sy"))
        out.append([int(e.get("page")) + 1, round(x, 1), round(y, 1), round(x + w, 1), round(y + h, 1)])
    return out


def songs() -> None:
    render([(song, source) for song, source, _ in SONGS_WITH_JUMPS])
    for song, source, why in SONGS_WITH_JUMPS:
        folder = JUMPS / song
        doc = pymupdf.open(folder / "score.pdf")
        doc.set_metadata({"title": f"OpenScore Lieder {song} (CC0)"})
        doc.save(OUT / f"{song}.pdf", garbage=4, deflate=True)
        order = _true_order(folder / "score.musicxml")
        (OUT / f"{song}.json").write_text(json.dumps(
            {"source": source, "tests": why, "order": order, "measures": measures(folder / "score.mpos")}) + "\n")
        print(f"{song}: {len(doc)} pages, {len(order)} measures played")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    pages()
    songs()


if __name__ == "__main__":
    main()
