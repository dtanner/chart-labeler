"""Makes PDF song charts playable on bass without reading staff notation: writes the name of
each bass note onto the chart, or turns the bass line into tab."""

from __future__ import annotations

import argparse
import hashlib
import os
import pickle
import sys
import tempfile
from pathlib import Path

import numpy as np
import pymupdf

from chart_labeler.label import (
    Label,
    StaffLabels,
    apply_key_signatures,
    group_by_staff,
    labels_for_staff,
    merge_readings,
)
from chart_labeler.omr import StaffRead, prepare, read_page
from chart_labeler.vector import has_music_font, read_document

LABELLED_SUFFIX = " (bass notes)"
TAB_FORMAT = ".musicxml"
MIN_CHORDS = 8  # chord names with a bass note under them, before inversions are reported
INVERTED = 0.25  # share of them off the chord's bass note at which --chords is suggested

# Each page is read once per resolution; the readings then vote.
RESOLUTIONS = (200, 150, 260)
# --fast reads once; 150 dpi was the most accurate single reading on the benchmark.
FAST_RESOLUTIONS = (150,)
VERIFIED = (0.85, 0.05, 0.05)  # red
UNVERIFIED = (0.95, 0.5, 0.0)  # orange
FONT = "hebo"  # Helvetica Bold, built into every PDF viewer
CAP_HEIGHT = 0.72
SHRINKS = 3  # times crowded labels may be made smaller


INK_DPI = 100


def _ink_map(page: pymupdf.Page) -> np.ndarray:
    """True where the page, as displayed, has dark print."""
    pix = page.get_pixmap(dpi=INK_DPI, colorspace=pymupdf.csGRAY, alpha=False)
    return np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width) < 150


def _find_spot(ink: np.ndarray, label: Label, width: float, height: float, unit: float) -> tuple[float, float]:
    """Picks the label's centre x and top y so that it covers no print.

    Tries, in order: just under the note, beside a note that hangs below the
    staff, then further down. Falls back to the least covered of those.
    """
    k = INK_DPI / 72
    below = max(label.y, label.staff_bottom) + 1.3 * unit
    spots = [(label.x, below + n * 0.3 * unit) for n in range(4)]
    if label.y > label.staff_bottom + 0.9 * unit:
        beside = label.y - height / 2
        spots += [(label.x + 1.2 * unit + width / 2, beside), (label.x - 1.2 * unit - width / 2, beside)]
    spots += [(label.x, below + n * 0.3 * unit) for n in range(4, 13)]
    best, best_ink = spots[0], None
    for x, top in spots:
        y0, y1 = int(top * k), int((top + height) * k) + 1
        x0, x1 = int((x - width / 2) * k), int((x + width / 2) * k) + 1
        covered = int(ink[max(y0, 0) : y1, max(x0, 0) : x1].sum())
        if covered == 0:
            return x, top
        if best_ink is None or covered < best_ink:
            best, best_ink = (x, top), covered
    return best


def _place(labels: list[Label], ink: np.ndarray) -> list[tuple[Label, pymupdf.Point, float]]:
    """Chooses a font size and baseline for every label of one staff.

    A label sits under its note, below the staff, or wherever nearby is free
    of print (stems, accents, pedal marks). Labels of closely spaced
    notes are nudged apart sideways, and shrunk where nudging is not enough,
    so they always stay in reading order.
    """
    unit = sum(l.unit for l in labels) / len(labels)
    base = 2.3 * unit
    pad = 0.25 * unit
    spots = [
        _find_spot(ink, l, pymupdf.get_text_length(l.text, FONT, base), CAP_HEIGHT * base, unit)
        for l in labels
    ]
    wanted = [x for x, _ in spots]
    tops = [top for _, top in spots]
    sizes = [base] * len(labels)

    def same_height(i: int, j: int) -> bool:
        return tops[j] < tops[i] + CAP_HEIGHT * sizes[i] and tops[i] < tops[j] + CAP_HEIGHT * sizes[j]

    for attempt in range(SHRINKS + 1):
        widths = [pymupdf.get_text_length(l.text, FONT, fs) for l, fs in zip(labels, sizes)]
        centres = list(wanted)
        for _ in range(200):
            moved = False
            for i in range(len(labels) - 1):
                # The next label at the same height, which may not be the next label:
                # one beside a low note can sit between two that are under the staff.
                j = next((j for j in range(i + 1, len(labels)) if same_height(i, j)), None)
                if j is None:
                    continue
                overlap = (widths[i] + widths[j]) / 2 + pad - (centres[j] - centres[i])
                if overlap > 0.01:
                    centres[i] -= overlap / 2
                    centres[j] += overlap / 2
                    moved = True
            if not moved:
                break
        crowded = [i for i in range(len(labels)) if abs(centres[i] - wanted[i]) > 0.9 * unit]
        if not crowded or attempt == SHRINKS:
            break  # the layout just computed matches the current sizes
        for i in crowded:
            sizes[i] = max(sizes[i] * 0.82, 0.55 * base)
    return [
        (l, pymupdf.Point(c - w / 2, top + CAP_HEIGHT * fs), fs)
        for l, c, w, top, fs in zip(labels, centres, widths, tops, sizes)
    ]


def _draw(page: pymupdf.Page, labels: list[Label]) -> None:
    to_page = page.derotation_matrix  # labels are in the page as displayed
    ink = _ink_map(page)
    for group in group_by_staff(labels):
        for label, point, fs in _place(group, ink):
            color = VERIFIED if label.verified else UNVERIFIED
            common = dict(fontname=FONT, fontsize=fs, rotate=page.rotation)
            origin = point * to_page
            # White halo first so the name stays readable over slurs and pedal marks.
            page.insert_text(origin, label.text, color=(1, 1, 1), fill=(1, 1, 1), render_mode=2,
                             border_width=0.2, **common)
            page.insert_text(origin, label.text, color=color, **common)


def _warn(text: str) -> None:
    print(f"\n  {text}", file=sys.stderr)


def read_labels(doc: pymupdf.Document, resolutions=RESOLUTIONS, progress=None,
                all_voices: bool = False, read=read_page, warn=_warn,
                keep_staffs: dict | None = None, keep_readings: list | None = None) -> list[list[Label]]:
    """Reads the whole document once per resolution and returns voted labels per page.

    A page that fails to read is left unlabelled in that reading, with a warning.
    keep_staffs, when given, receives the first reading's staves per page number;
    keep_readings receives every reading's staves: reading -> page -> staves.
    """
    runs: list[list[list[Label]]] = []  # run -> page -> labels
    with tempfile.TemporaryDirectory() as tmp:
        for run, dpi in enumerate(resolutions):
            staffs_in_order: list[StaffLabels] = []
            pages: list[list[Label]] = []
            kept: list[list[StaffRead]] = []
            for number, page in enumerate(doc, start=1):
                if progress:
                    progress(run, number)
                image_path = str(Path(tmp) / f"page-{dpi}-{number}.png")
                page.get_pixmap(dpi=dpi, alpha=False).save(image_path)
                try:
                    staffs = read(image_path, scale=72 / dpi)
                except Exception as error:
                    warn(f"page {number} could not be read at {dpi} dpi: {type(error).__name__}: {error}")
                    staffs = []
                if keep_staffs is not None and run == 0:
                    keep_staffs[number] = staffs
                kept.append(staffs)
                page_staffs = [labels_for_staff(s, all_voices) for s in staffs]
                staffs_in_order.extend(page_staffs)
                pages.append([l for s in page_staffs for l in s.labels])
            apply_key_signatures(staffs_in_order)
            runs.append(pages)
            if keep_readings is not None:
                keep_readings.append(kept)
    return [merge_readings([run[p] for run in runs]) for p in range(doc.page_count)]


def _progress(doc: pymupdf.Document, fast: bool):
    total = len(FAST_RESOLUTIONS if fast else RESOLUTIONS)

    def progress(run: int, number: int) -> None:
        print(f"\r  reading {run + 1} of {total}: page {number}/{doc.page_count}   ",
              end="", file=sys.stderr, flush=True)

    return progress


def label_pdf(src: Path, dst: Path, fast: bool = False, all_voices: bool = False,
              keep_staffs: dict | None = None) -> list[list[Label]]:
    """Labels src into dst. A PDF whose music is drawn with a music font (exported from
    notation software) is read from the font; any other is read by the recognition models.

    keep_staffs receives the recognition's staves per page, and stays empty for a PDF read
    from its font.
    """
    doc = pymupdf.open(src)
    pages = read_document(doc, all_voices)
    if pages is not None:
        print("  read from the PDF's music font", file=sys.stderr)
    else:
        _prepare()
        resolutions = FAST_RESOLUTIONS if fast else RESOLUTIONS

        pages = read_labels(doc, resolutions, _progress(doc, fast), all_voices, keep_staffs=keep_staffs)
        print(file=sys.stderr)
    for page, labels in zip(doc, pages):
        _draw(page, labels)
    doc.save(dst, garbage=3, deflate=True)
    return pages


def song_name(src: Path) -> str:
    """The input's name without chart-labeler's own suffix."""
    return src.stem.removesuffix(LABELLED_SUFFIX)


def _jobs(sources: list[Path], output: Path | None, linear: bool = False, shape: str = "",
          tab: bool = False, chords: bool = False, simple: bool = False) -> list[tuple[Path, Path]]:
    """Pairs every input with its output file, or exits before any work is done.

    shape ("ipad") goes into the names, so that the versions of a song
    can lie side by side.
    """
    suffix = f"{LABELLED_SUFFIX[:-1]}, {shape})" if shape else LABELLED_SUFFIX
    kind = ", chords" if chords else ", simple" if simple else ""
    ending = f" (bass tab{kind}){TAB_FORMAT}" if tab else f"{suffix}.pdf"
    jobs = []
    for src in sources:
        if not src.is_file():
            sys.exit(f"Not a file: {src}")
        if linear:
            dst = (output or src.parent / "linear") / f"{song_name(src)}{f' (linear, {shape})' if shape else ''}.pdf"
        elif output is None:
            dst = src.with_name(f"{src.stem}{ending}")
        elif output.is_dir() or len(sources) > 1:
            dst = output / f"{src.stem}{ending}"
        else:
            dst = output
        jobs.append((src, dst))
    inputs = {src.resolve() for src, _ in jobs}
    seen: dict[Path, Path] = {}
    for src, dst in jobs:
        if dst.resolve() in inputs:
            sys.exit(f"The output {dst} would overwrite an input file; choose another -o")
        if dst.resolve() in seen:
            sys.exit(f"{seen[dst.resolve()]} and {src} would both be written to {dst}; "
                     "write them into different folders")
        seen[dst.resolve()] = src
    return jobs


def _readings(src: Path, work: Path, fast: bool, all_voices: bool) -> tuple[list[list[Label]], list]:
    """The labels per page and the staves of every reading, read once and kept in the work folder."""
    kept = work / "readings.pkl"
    if kept.exists():
        print("  using the notes read on an earlier run", file=sys.stderr)
        return pickle.loads(kept.read_bytes())
    # The note lengths always come from the recognition models; a music font
    # gives better names, where there is one.
    doc = pymupdf.open(src)
    _prepare()
    readings: list = []
    labels = read_labels(doc, FAST_RESOLUTIONS if fast else RESOLUTIONS, _progress(doc, fast),
                         all_voices, keep_readings=readings)
    labels = read_document(doc, all_voices) or labels
    print(file=sys.stderr)
    work.mkdir(parents=True, exist_ok=True)
    part = work / "readings.part.pkl"
    part.write_bytes(pickle.dumps((labels, readings)))
    part.replace(kept)
    return labels, readings


def _song_tab(src: Path, labels, readings, chords: bool, simple: bool = False):
    """The tab of a song: the piano's bass line, with `simple` one or two notes of it a bar, or
    with `chords` the bass notes of its chord names. Says where the piano's bass is not the chord's bass, which can make a tab sound
    as if it were in another key. None when there is nothing to write."""
    from chart_labeler.chords import chord_tab, inversions, read_chords, simple_tab
    from chart_labeler.tab import read_tab

    tab = read_tab(labels, readings)
    names = read_chords(pymupdf.open(src))
    if chords:
        if not names:
            print("  No chord names were found in this chart's text; no tab written.", file=sys.stderr)
            return None
        return chord_tab(tab, names)
    off, struck = inversions(tab, names)
    if simple:
        tab = simple_tab(tab, names)
    if struck >= MIN_CHORDS and off:
        bars = sorted({o.bar for o in off})
        print(f"  Under {len(off)} of {struck} chord names the piano's lowest note is not the chord's bass note "
              f"(an inversion), in bars {', '.join(map(str, bars))}.", file=sys.stderr)
        if len(off) >= INVERTED * struck:
            print("  If the tab sounds as if it were in another key, try --chords: the chord names' bass notes.",
                  file=sys.stderr)
    return tab


def _tab(jobs: list[tuple[Path, Path]], fast: bool, all_voices: bool, chords: bool = False,
         simple: bool = False) -> None:
    from chart_labeler.tab import to_musicxml

    for src, dst in jobs:
        print(f"Reading {src.name}", file=sys.stderr)
        labels, readings = _readings(src, work_dir(src, fast, all_voices), fast, all_voices)
        tab = _song_tab(src, labels, readings, chords, simple)
        if tab is None:
            continue
        if not tab.notes:
            print("  No bass-clef notes were found in this chart; no tab written.", file=sys.stderr)
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(to_musicxml(tab, song_name(src)))
        print(f"Wrote {dst}", file=sys.stderr)
        print(f"  {len(tab.notes)} notes in {len(tab.bars)} bars", file=sys.stderr)
        if tab.raised:
            print(f"  {tab.raised} notes are an octave higher than the rest, as the line goes below the low E string", file=sys.stderr)
        if tab.doubtful:
            print(f"  Rhythm does not add up in bars {', '.join(map(str, tab.doubtful))}", file=sys.stderr)
        for note in tab.missing:
            print(f"  Left out: {note.name} on page {note.page} (its place in the rhythm is unknown)", file=sys.stderr)


def cache_root() -> Path:
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Caches" / "chart-labeler"
    return Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "chart-labeler"


def work_dir(src: Path, fast: bool, all_voices: bool) -> Path:
    """Where the intermediate files of one input live: same chart and options, same folder."""
    digest = hashlib.sha256(src.read_bytes())
    digest.update(f"fast={fast} all_voices={all_voices}".encode())
    return cache_root() / digest.hexdigest()[:24]


def _report_labels(pages: list[list[Label]]) -> None:
    total = sum(len(p) for p in pages)
    if total == 0:
        print("  No bass-clef notes were found in this chart.", file=sys.stderr)
        return
    doubtful = [(n, l) for n, p in enumerate(pages, start=1) for l in p if not l.verified]
    print(f"  {total} bass notes labelled: {total - len(doubtful)} in red (checks agreed), "
          f"{len(doubtful)} in orange (less certain)", file=sys.stderr)
    for number, label in doubtful:
        print(f"    page {number}: {label.text} - {label.why}", file=sys.stderr)


def _labelled_copy(src: Path, work: Path, fast: bool, all_voices: bool) -> tuple[Path, dict]:
    """The labelled chart and homr's staves per page (in points), read once and kept in the
    work folder for later runs."""
    labelled, staves = work / "labelled.pdf", work / "staves.pkl"
    if labelled.exists() and staves.exists():
        print("  using the labels read on an earlier run", file=sys.stderr)
        return labelled, pickle.loads(staves.read_bytes())
    work.mkdir(parents=True, exist_ok=True)
    part = work / "labelled.part.pdf"
    kept: dict = {}
    _report_labels(label_pdf(src, part, fast=fast, all_voices=all_voices, keep_staffs=kept))
    staves.write_bytes(pickle.dumps(kept))
    part.replace(labelled)
    return labelled, kept


def _ipad(jobs: list[tuple[Path, Path]], fast: bool, all_voices: bool) -> None:
    from chart_labeler.ipad import fit

    for src, dst in jobs:
        print(f"Reading {src.name}", file=sys.stderr)
        labelled, _ = _labelled_copy(src, work_dir(src, fast, all_voices), fast, all_voices)
        count = fit(labelled, dst)
        print(f"Wrote {dst} ({count} pages)", file=sys.stderr)


def _linear(jobs: list[tuple[Path, Path]], spec_path: Path | None, fast: bool, all_voices: bool,
            ipad: bool = False, with_tab: bool = False, chords: bool = False, simple: bool = False) -> None:
    from chart_labeler.ipad import PORTRAIT, PPI
    from chart_labeler.linear import SpecError, linearize, parse
    from chart_labeler.linear.compose import LETTER, screen_sheet
    sheet = screen_sheet(*PORTRAIT, PPI) if ipad else LETTER

    spec = None
    if spec_path is not None:
        try:
            spec = parse(spec_path.read_text())
        except OSError as error:
            sys.exit(f"Could not read the spec {spec_path}: {error.strerror}")
        except SpecError as error:
            sys.exit(f"{spec_path}: {error}")
    for src, dst in jobs:
        print(f"Reading {src.name}", file=sys.stderr)
        work = work_dir(src, fast, all_voices)
        tab = None
        if with_tab:  # the strips come from the chart as it is: the tab has the note names
            labels, readings = _readings(src, work, fast, all_voices)
            tab = _song_tab(src, labels, readings, chords, simple)
            if tab is None:
                continue
            labelled, staves = src, {} if has_music_font(pymupdf.open(src)) else dict(enumerate(readings[0], start=1))
        else:
            labelled, staves = _labelled_copy(src, work, fast, all_voices)
        try:
            result = linearize(labelled, dst, spec, song_name(src), work, staves, sheet, tab)
        except SpecError as error:
            sys.exit(f"{spec_path}: {error}")
        print(f"Wrote {dst} ({result.pages} pages{', read as a scan' if result.scan else ''})", file=sys.stderr)
        if result.fixed:
            print(f"  {len(result.fixed)} crop{'s' if len(result.fixed) > 1 else ''} made taller "
                  "to keep lyrics and note names whole", file=sys.stderr)
        for issue in result.problems:
            print(f"  Check page {issue.page}, line {issue.system + 1} of the original: "
                  f"{issue.kind} may be cut off ({issue.text[:50]})", file=sys.stderr)
        for note in result.lost:
            print(f"  Check: {note.name} on page {note.page} is not in the tab; its staff was not found", file=sys.stderr)
        for page, system in result.empty:
            print(f"  Check page {page}, line {system + 1} of the original: it has no bass notes in the tab",
                  file=sys.stderr)
        if result.draft_spec is None:
            continue
        if result.jumps:
            print("  Play order worked out from the chart's marks; each jump is a blue line:", file=sys.stderr)
            for jump in result.jumps:
                print(f"    {jump}", file=sys.stderr)
        else:
            print("  No repeats or jumps were found, so it plays straight through.", file=sys.stderr)
        for note in result.notes:
            print(f"  Check: {note}", file=sys.stderr)
        print(f"  If the order is wrong, correct {result.draft_spec}\n"
              f"  (the pages in {result.previews[0].parent if result.previews else work} show the numbers)\n"
              "  and run again with --spec pointing at it.", file=sys.stderr)


def _prepare() -> None:
    try:
        prepare()
    except Exception as error:
        sys.exit(f"Could not load the recognition models: {type(error).__name__}: {error}")


EXAMPLES = """\
what each choice writes:
  chart-labeler song.pdf                          the chart with its bass notes named
  chart-labeler --linear song.pdf                 the same without jumps: voice and bass staves in playing order
  chart-labeler --linear --tab song.pdf           voice staff, lyrics and chord names, with bass tab underneath
  chart-labeler --linear --tab --ipad song.pdf    the same on pages for an iPad
  chart-labeler --tab song.pdf                    only the tab, as a MusicXML file for MuseScore
  chart-labeler --linear --tab --simple song.pdf  the piano's bass line with one or two notes a bar
  chart-labeler --linear --tab --chords song.pdf  the chord names' bass notes instead of the piano's

which bass line: start with the piano's. Too busy but sounds right: --simple.
Sounds in the wrong key, or many inversions reported: --chords. (README: "Which bass line?")

Orange marks what is uncertain, but a note or rhythm that is not marked can be wrong too.
"""


def main() -> None:
    parser = argparse.ArgumentParser(prog="chart-labeler", description=__doc__, epilog=EXAMPLES,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("pdf", nargs="+", type=Path, help="the chart(s): PDFs, scanned or exported from notation software")
    parser.add_argument("-o", "--output", type=Path,
                        help="output file (single input) or directory; "
                             "default: beside the input, named after it. "
                             "With --linear always a directory, by default 'linear' beside the input")
    parser.add_argument("--fast", action="store_true",
                        help="read each page once instead of three times (quicker, fewer checks)")
    parser.add_argument("--all-voices", action="store_true",
                        help="also label notes played above a held bass note "
                             "(by default only the held note is labelled)")
    parser.add_argument("--linear", action="store_true",
                        help="write a linear chart instead: the labelled bass and vocal lines "
                             "in the order they are played, with repeats and jumps written out")
    parser.add_argument("--spec", type=Path,
                        help="with --linear: the play-order file to follow (one input only)")
    parser.add_argument("--ipad", action="store_true",
                        help="pages in the shape of an 11-inch iPad's screen, trimmed to the music "
                             "so that it is as large as possible; with or without --linear")
    parser.add_argument("--tab", action="store_true",
                        help="write the bass line as tab for a 4-string bass in standard tuning (experimental). "
                             "With --linear: a tab staff under the vocal line, in place of the bass staff. "
                             "Alone: '<name> (bass tab).musicxml', to open, play and print in MuseScore")
    parser.add_argument("--chords", action="store_true",
                        help="with --tab: play the bass note of each printed chord name (the note after a slash, "
                             "else the root), once per chord and bar, instead of the piano's left hand. "
                             "Needs chord names in the PDF's text")
    parser.add_argument("--simple", action="store_true",
                        help="with --tab: a simpler bass line, the piano's first note of each bar and one where the "
                             "chord changes, each held until the next")
    args = parser.parse_args()
    if args.chords and not args.tab:
        parser.error("--chords goes with --tab")
    if args.simple and not args.tab:
        parser.error("--simple goes with --tab")
    if args.simple and args.chords:
        parser.error("--simple and --chords are two different bass lines; choose one")
    if args.tab and args.ipad and not args.linear:
        parser.error("--tab --ipad needs --linear as well")
    if args.spec and not args.linear:
        parser.error("--spec goes with --linear")
    if args.spec and len(args.pdf) > 1:
        parser.error("--spec describes one chart; give one PDF with it")
    if args.linear and args.output and args.output.suffix.lower() == ".pdf":
        parser.error("with --linear, -o is the folder to write into")
    if args.tab and not args.linear and args.output and args.output.suffix.lower() == ".pdf":
        parser.error("--tab alone writes a MusicXML file, not a PDF; add --linear for a PDF")
    jobs = _jobs(args.pdf, args.output, linear=args.linear,
                 shape=", ".join(["tab"] * (args.tab and args.linear) + ["chords"] * (args.chords and args.linear)
                                 + ["simple"] * (args.simple and args.linear) + ["ipad"] * args.ipad),
                 tab=args.tab and not args.linear, chords=args.chords, simple=args.simple)
    if args.tab and not args.linear:
        _tab(jobs, args.fast, args.all_voices, args.chords, args.simple)
        return
    if args.linear:
        _linear(jobs, args.spec, args.fast, args.all_voices, args.ipad, args.tab, args.chords, args.simple)
        return
    if args.ipad:
        _ipad(jobs, args.fast, args.all_voices)
        return
    for src, dst in jobs:
        dst.parent.mkdir(parents=True, exist_ok=True)
        print(f"Reading {src.name}", file=sys.stderr)
        pages = label_pdf(src, dst, fast=args.fast, all_voices=args.all_voices)
        print(f"Wrote {dst}", file=sys.stderr)
        _report_labels(pages)


if __name__ == "__main__":
    main()
