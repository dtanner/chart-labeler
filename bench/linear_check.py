"""Measures the crop checks against the cut lines written by hand into the specs.

    python -I bench/linear_check.py SOURCES [slug ...]

For each song the spec is composed without its cut lines: the checks should
find the strips that were cut by hand. Then with them: what the checks still
report are either misses of the hand review or false alarms.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import pymupdf

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from chart_labeler.linear import looks_scanned, render_pages  # noqa: E402
from chart_labeler.linear.check import check, fix, page_words  # noqa: E402
from chart_labeler.linear.compose import Chart  # noqa: E402
from chart_labeler.linear.layout import deskew  # noqa: E402
from chart_labeler.linear.spec import parse  # noqa: E402

DATA = ROOT / "bench-data" / "linear"


def main() -> None:
    sources, only = Path(sys.argv[1]), set(sys.argv[2:])
    found = wanted = extra = left = 0
    for slug, file, title in csv.reader(open(DATA / "songs.tsv"), delimiter="\t"):
        if only and slug not in only:
            continue
        text = (DATA / "specs" / f"{slug}.txt").read_text()
        doc = pymupdf.open(sources / file)
        images = render_pages(doc)
        spec = parse(text)
        scan = spec.scan if spec.scan is not None else looks_scanned(doc, images)
        if scan:
            images = {n: deskew(im) for n, im in images.items()}
        hand = dict(spec.cut)
        spec.cut = {}
        chart = Chart(images, spec, scan)
        words = page_words(chart, doc)
        issues = check(chart, chart.items, words)
        keys = {(i.page, i.system, i.staff) for i in issues}
        hit = keys & set(hand)
        found += len(hit)
        wanted += len(hand)
        extra += len(keys - set(hand))
        fixed, rest = fix(chart, words)
        print(f"{slug:13} hand cuts {len(hand):2}, found {len(hit):2}, other reports {len(keys - set(hand)):2}, "
              f"fixed {len(fixed):2}, left {len(rest)}", flush=True)
        for key in sorted(set(hand) - keys):
            print(f"    missed cut p{key[0]}s{key[1]}k{key[2]}: {hand[key]}")
        for i in issues:
            k = (i.page, i.system, i.staff)
            mark = "hand" if k in hand else "NEW "
            print(f"    {mark} {i.kind:7} {i.spec_line() or 'cannot fix'}  [{i.text[:60]}]"
                  + (f"  hand: {hand[k]}" if k in hand else ""))
        for i in rest:
            print(f"    LEFT {i.kind:7} p{i.page}s{i.system}k{i.staff} [{i.text[:60]}]")
        left += len(rest)
    print(f"found {found} of {wanted} hand cuts; {extra} other reports; {left} left after fixing")


if __name__ == "__main__":
    main()
