# chart-labeler

Writes the name of each bass note onto a PDF song chart, so the bass line can
be played without reading staff notation. It can also turn the bass line into
tab, under the printed vocal line and lyrics. Works on scans, phone photos saved
as PDF, and PDFs exported from notation software. Runs entirely on your own
computer; nothing is uploaded.

![Piano bass staff with each note's name printed in red underneath](docs/example.png)

*Beethoven, "Mailied" Op. 52 No. 4, from [OpenScore Lieder](https://github.com/OpenScore/Lieder)
(CC0), as labelled by chart-labeler.*

## Use

Needs [uv](https://docs.astral.sh/uv/). Clone the repository, then run the
`chart-labeler` file in it. It is a uv script: the first run fetches Python 3.13
and the dependencies listed at its top, at the versions in `chart-labeler.lock`.

```sh
git clone https://github.com/dtanner/chart-labeler.git
cd chart-labeler
./chart-labeler "/path/to/song.pdf"
```

It works from any directory, so it can be linked onto the PATH once and then
used anywhere:

```sh
ln -s "$PWD/chart-labeler" ~/.local/bin/chart-labeler
chart-labeler "/path/to/song.pdf"
```

This writes `song (bass notes).pdf` next to the original. The original is not
changed. Several PDFs can be given at once; they are all checked before any is
read. The first run also downloads the recognition models (about 250 MB). A 5-page song takes about 2 minutes.
A PDF exported from notation software such as MuseScore takes about a second
instead: its notes are read from the music font it is drawn with (below).

Options:

- `-o PATH` output file, or a directory when labelling several PDFs (with `--linear`
  always a directory)
- `--all-voices` also label notes played above a held bass note
- `--fast` read each page once instead of three times
- `--linear` write a linear chart instead (below)
- `--spec FILE` with `--linear`: the play order to follow
- `--tab` write the bass line as tab (below; experimental): with `--linear` under the
  vocal line, alone as a MusicXML file
- `--ipad` pages for an iPad's screen (below), with or without `--linear`

## Pages for an iPad

`--ipad` makes the pages the shape of an 11-inch iPad's screen and the music as
large as fits: the paper's margins, the publisher's footer and Musicnotes'
licence page are left out. Marks written beside the music are kept.

Each page of the chart becomes one screen, with the notes up to 17% larger than
on the whole page. `--linear --ipad` lays the linear chart out for the screen.

The versions of a song get different names, such as
`song (bass notes, ipad).pdf` and `song (linear, ipad).pdf`. Labels are
kept in the cache folder, so a second version of the same song takes seconds.

A PDF has no fixed size on a screen: the viewer scales each page to fit, and
only the page's shape matters. On a 13-inch iPad the same files leave a narrow
strip at the sides. The shape is `PORTRAIT` in `chart_labeler/ipad.py`.

## Bass tab (experimental)

```sh
chart-labeler --linear --tab "/path/to/song.pdf"          # add --ipad for an iPad's screen
```

This writes `linear/song (linear, tab).pdf`: the vocal staff with its lyrics and chord
names as printed, and under it the bass line as a tab staff in place of the piano's
staves. Where nobody sings (an intro or ending printed for piano alone), the piano's upper
staff stands above the tab instead. As in every linear chart (below), repeats and jumps are written out.

- Each fret number stands where its note is printed, so it lines up with the words.
- A number in brackets, `(3)`, is held over, not plucked again.
- The note's name is under it: red, or orange with a question mark when uncertain.
- The marks under the staff give the length: none for a whole note, a short stem for a
  half, a long stem for a quarter, flags for shorter notes, a dot for a dotted one. They
  are left out in a bar whose notes do not add up to the time signature.

The tab is for a 4-string bass in standard tuning. Notes are played where a bass player
reads them, an octave below the piano; where the line goes below the low E string it is
raised an octave. Frets are chosen to move the hand little.

Check a new chart against the original before relying on it: a wrong note or length is
not always marked. The command names the lines of the chart that have no bass notes in the
tab. The bass line is the one in the chart, usually the piano's left hand, which may not be
what the bass plays on a recording. Hand-written notes near the staves can be cut off.

### Which bass line?

The tab can play one of three lines. Each is a separate file, so you can make all three
and play whichever suits the song. Once the chart has been read, each extra version takes
seconds.

| Option | Plays | Notes a bar | Inversions | Needs chord names |
| --- | --- | --- | --- | --- |
| *(none)* | the piano's left hand, as printed | all of them | as the piano plays them | no |
| `--simple` | the piano's left hand, thinned | one or two | as the piano plays them | no, but uses them |
| `--chords` | the bass note of each chord name | one per chord | no: the root, or the note after a slash | yes |

The tab run says when the piano often plays inversions ("Under 12 of 40 chord names the
piano's lowest note is not the chord's bass note…"). That report helps you choose:

- **Start without an option.** If the piano's bass line sounds good on bass and you can
  keep up with it, it is the arranger's line and the most faithful one.
- **Too many notes, but it sounds right**: `--simple`. It keeps the piano's own notes,
  so it keeps the arranger's choices, inversions included, with fewer of them.
- **It sounds in the wrong key, or the report lists many inversions**: `--chords`. It plays
  what a bass player in a band would play from the chord names, and it fits the guitar and
  keys whatever the piano's left hand does. If the piano plays B under an Em chord and E
  under a C chord, `--chords` plays E and C.
- **The piano's left hand doubles the melody** (busy runs, notes jumping by more than an
  octave): `--chords`. `--simple` would keep the first note of each run, which is still
  the melody.
- **No chord names in the PDF** (most scans): only the piano's line and `--simple` can be
  made. `--simple` then keeps a new bass note halfway through the bar where there is one.
- **You know the recording**: none of the three is the recorded bass part. Where it
  matters, a MIDI or Guitar Pro file of the recording is the better source.

### Inversions and `--chords`

A piano's left hand often plays a chord over its 3rd or 5th rather than its root: under a
C chord it plays E or G. On bass that can sound as if the song were in another key. Where the
PDF has its chord names as text (most charts from Musicnotes or notation software do; scans
do not), the tab run lists the bars where the piano's lowest note is not the chord's bass
note, which is the note after a slash (`A/E`: E), or else the root.

```sh
chart-labeler --linear --tab --chords "/path/to/song.pdf"   # writes "song (linear, tab, chords).pdf"
```

`--chords` plays the bass note of each chord name instead of the piano's left hand: where the
name stands, and again on the first beat of each bar the chord goes on into. It is a plain
line that fits the band's chords, low on the neck. The chord names come from the PDF's own
text, so a mistake there, or a name of a scan's hidden text layer that stands a little off,
goes into the tab. Where you would rather play the root under a slash chord, as A under
`A/E`, play the root: the tab follows the chart.

### A simpler line: `--simple`

```sh
chart-labeler --linear --tab --simple "/path/to/song.pdf"   # writes "song (linear, tab, simple).pdf"
```

`--simple` keeps the piano's bass line but thins it: the first note of each bar, and the note
where the chord changes within the bar (from the chord names; without them, a new bass note
half way through the bar). Each note is held until the next. It has about half the notes or
fewer. It follows the piano, inversions included; `--chords` follows the chord names.

### Checking a new song

Things to check, learnt from correcting tabs by hand:

- **A tab that "sounds in the wrong key"**: check the inversions first, then try `--chords`.
- **A piano left hand that doubles the melody** (busy runs in the tab): play the chord's bass
  note instead, `--chords`, or a thinner line, `--simple`.
- **A recording sounds different**: the chart's bass line is an arrangement. A MIDI or Guitar
  Pro file of the original recording is a better source for those bars.
- **Words printed after the music** as a block of verses are not put under the repeats; the
  repeats show the first verse's words.
- **Scans** may need their barlines given in a `--spec` (below), and other staves such as an
  alto or a violin part read as bass; look for notes that do not fit the chord.

### For MuseScore

`--tab` without `--linear` writes `song (bass tab).musicxml`, only the bass line. Open it
in [MuseScore](https://musescore.org) (free) to hear it, correct it or print it. Each line
of the tab is one line of the chart. Orange marks what is uncertain: a note, `rhythm?` over
a bar that does not add up, and `missing: A` where the chart has a note that could not be
placed in the rhythm. Repeat signs are kept, but 1st and 2nd endings, D.S., D.C., codas,
lyrics and chord names are not.

The lengths of the notes always come from the recognition models, so the first tab of a
song takes minutes even for a PDF from notation software. What was read is kept in the cache
folder, and the next one is quick.

## Linear charts

Repeats, 1st and 2nd endings, D.S., D.C. and codas send the player back and
forth through a chart. `--linear` writes the chart out in the order it is
played, so it reads straight through from top to bottom:

```sh
chart-labeler --linear "/path/to/song.pdf"
```

This labels the bass notes and writes `linear/song.pdf` next to the original
(or into the folder given with `-o`). Each line keeps the vocal staff with its
lyrics, for cueing, and the piano bass staff with its note names; the piano's
treble staff is dropped. A blue line marks each place where a jump was
written out ("D.S. - back to the sign"). The labels are kept in a cache folder,
so running it again on the same chart skips the slow reading step.

The play order is worked out from the marks printed on the chart: repeat
signs, 1st and 2nd endings, the segno and coda signs, and the words D.S. (or Dal Segno), D.C. (or Da Capo),
To Coda, Coda, Fine, "play 3 times" and "repeat and fade". Repeat signs come
from the music recognition (or the music font, for a PDF from notation
software), endings and signs are found in the page image, and
words are read from the PDF's text or, for scans, by OCR. The command lists
each jump it wrote out, and anything it found but could not follow.

It follows the usual rules: a repeat is played twice unless the chart says
otherwise; after a D.S. or D.C., repeats already played are not taken again and
the last ending is played. A page that repeats the first page's title (a
separate part, say) is left out.

The staves and barlines of a PDF from notation software are taken from the
music it draws; on other PDFs and scans they are found in the page image.
Where that leaves a staff of a scan on its own, the music recognition decides
which staves belong together.

After laying out the chart it checks every row: a lyric or a note name that
the crop would cut off, or two rows that would show the same strip twice. It
moves the crop's edge to fix that, and reports what it cannot fix (lyrics that
run into the dropped piano staff, say).

Hand-written marks are not read, and neither is a repeat count implied only
by numbered verses. When the order is wrong, correct the spec the command
saved (its path is printed, next to page previews marked with the page, system
and bar numbers) and run again with `--spec` pointing at it. Spec lines look
like this:

```
title: My Song
// page 2 system 0 through page 5 system 0
2.0-5.0
// a line starting with # becomes a blue label row
# D.S. - back to the sign (m. 6)
// page 2 system 1 from bar 1, through page 3 system 2
2.1.1-3.2
// a single bar: page 3 system 0 bar 0
3.0.0
```

Systems and bars count from 0 on each page. The full format, including
corrections for staves the detector missed, is described at the top of
`chart_labeler/linear/spec.py`.

The segno and coda signs are matched against images of them rendered from
the Bravura, Leland, Finale Maestro, Finale Broadway, Gootville and MuseJazz
music fonts, which are under the SIL Open Font License
(`bench/make_sign_templates.py` makes them).

## What gets labelled

On piano scores, the bottom (bass-clef) staff of each system. On single-staff
parts, any staff in bass clef. For each beat position the lowest note is
named, with its sharp or flat from the key signature or an accidental applied:
`Db`, `F#`, `C`.

When a low note is held while other notes move above it on the same staff,
only the held note is labelled, because that is the bass. `--all-voices`
labels the moving notes too.

## Colours

- **Red**: the checks below agreed. That makes a wrong name unlikely, not
  impossible: the checks can agree on the same mistake.
- **Orange**: less certain. The command prints the reason for each one.
  Usually the note name is right and only its exact position could not be
  confirmed.

## PDFs from notation software

A PDF exported from MuseScore (or other software that draws music with a
[SMuFL](https://www.smufl.org/) font such as Leland or Bravura) holds every
notehead, clef and accidental as a character whose code says what it is, at
the exact place it is printed. Such a PDF is read from that font, without the
recognition models: each note's name follows from its height on the staff, the
clef, the key signature, the accidentals earlier in the bar, and a tie from a
note before it. Nothing is guessed, so every label is red. Notes above a held
bass note are found from the stems, rests and note lengths, and left out as
above.

## How it checks itself

Every other PDF (a scan, a photo, a PDF from a publisher's own software) is
read by recognition. Recognition uses [homr](https://github.com/liebharc/homr). Each note must pass:

1. The pitch the model reads has to coincide with a notehead found separately
   at the matching height on the staff.
2. Each page is read three times at different resolutions; the readings vote.
3. Noteheads many ledger lines below the staff are searched for separately
   and measured against the printed staff lines. When the low note of an
   octave was read differently from the note it doubles (C over "E"), the
   notehead's position decides.
4. Accidentals that the readings disagree on are settled by the key signature.
   After a key change in the middle of a line, the key is taken from the start
   of the next line, where it is printed in full. A key signature that differs
   from the lines before and after it was misread, and is replaced by theirs.
5. A staff is labelled only when most readings agree it is a bass part, so a
   vocal line or the piano's right hand does not get labels.

Known limit: double flats and double sharps are read as plain notes (`Bbb`
comes out as `B`), and can be printed in red.

## Development

```sh
uv run pytest
```

The dependencies are listed twice: in `pyproject.toml` for development, and at
the top of `chart-labeler` for the launcher, with its own lock file. A test
checks that the two lists match. After changing them, run `uv lock` and
`uv lock --script chart-labeler`.

GitHub Actions runs the tests on every push.

### Measuring accuracy

`bench/bench.py` scores the labeller against scores whose notes are known:
songs for voice and piano from [OpenScore Lieder](https://github.com/OpenScore/Lieder),
rendered to PDF by MuseScore 4, which also exports each note and its place on
the page. Every label is compared with the note printed there.

```sh
.venv/bin/python -I bench/bench.py build     # render the sample, write the answer keys
.venv/bin/python -I bench/bench.py scans     # scan-like copies (crooked, blurred, noisy)
.venv/bin/python -I bench/bench.py score --scans
.venv/bin/python -I bench/bench.py show      # crops around each error, in bench-data/errors
```

`build` expects the Lieder repository in `bench-data/lieder` and the list of
scores to use in `bench-data/sample.txt`. The first `score` takes about half an
hour; later runs reuse the stored recognition results and take a few minutes.
The column to watch is `RED WRONG`: a wrong name printed as certain.
The sample's PDFs come from MuseScore, so `score` reads them from their music
font as the program does; `score --homr` reads them by recognition instead,
which is how scans and other PDFs are read (the scan-like copies always are).

`bench/tab_check.py [--scans]` compares the notes and the rhythm of `--tab` with the same
scores, bar by bar; `WRONG,SILENT` counts the wrong bars without an orange mark.

`bench/linear_regress.py` rebuilds linear charts from specs kept in
`bench-data/linear/` and compares them with charts already checked by eye.
`bench/linear_check.py` runs the crop checks on those charts without the
crop corrections written into their specs, and lists which corrections the
checks found again. `bench/linear_draft.py` drafts the play order of those charts and compares it
with their specs; `linear_draft.py lieder` does the same for the Lieder songs
with repeats, against the order their MusicXML gives, and
`linear_draft.py lieder --songs=bench-data/jumps` for twelve Lieder songs with
D.S. or D.C. (two of them print no jump: theirs is hidden, for playback only).

```sh
.venv/bin/python -I bench/linear_regress.py SOURCES APPROVED   # charts in SOURCES, checked ones in APPROVED
.venv/bin/python -I bench/linear_check.py SOURCES
.venv/bin/python -I bench/linear_draft.py read SOURCES          # homr's reading of each page, cached
.venv/bin/python -I bench/linear_draft.py score SOURCES
.venv/bin/python -I bench/linear_draft.py lieder [--homr] [--songs=bench-data/jumps]
.venv/bin/python -I bench/make_fixtures.py                      # rewrite tests/fixtures
```

`SOURCES` holds the labelled charts named in `bench-data/linear/songs.tsv`.

The tests use OpenScore Lieder scores (CC0; the embedded Leland font is under
the SIL Open Font License), in `tests/fixtures`: pages of four of the
benchmark's scores, to read note names from, and five whole songs with
repeats, endings, D.S., D.C. and Fine, to draft the play order of.
`bench/make_fixtures.py` writes them, with the notes each page's answer key
expects and the order each song is played in.

## License

GNU Affero General Public License v3.0 or later (see `LICENSE`), matching
[homr](https://github.com/liebharc/homr), which does the music reading.
