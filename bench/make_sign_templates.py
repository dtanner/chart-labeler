"""Renders the segno and coda reference images in chart_labeler/linear/signs.

    python -I bench/make_sign_templates.py

Needs MuseScore 4's fonts. All of them are under the SIL Open Font License.
"""

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONTS = Path("/Applications/MuseScore 4.app/Contents/Resources/fonts")
OUT = Path(__file__).resolve().parent.parent / "chart_labeler" / "linear" / "signs"
FACES = ["BravuraText", "Leland", "FinaleMaestroText-Regular", "FinaleBroadwayText", "GootvilleText", "MuseJazzText"]
SIGNS = {"segno": "", "coda": ""}
HEIGHT = 48  # px of the glyph's ink


def main() -> None:
    OUT.mkdir(exist_ok=True)
    for face in FACES:
        font = ImageFont.truetype(str(FONTS / f"{face}.otf"), 200)
        for name, char in SIGNS.items():
            im = Image.new("L", (400, 400), 255)
            ImageDraw.Draw(im).text((100, 50), char, font=font, fill=0)
            ink = np.asarray(im) < 128
            if not ink.any():
                print(f"{face}: no {name}")
                continue
            ys, xs = np.where(ink)
            crop = im.crop((xs.min(), ys.min(), xs.max() + 1, ys.max() + 1))
            crop = crop.resize((max(1, round(crop.width * HEIGHT / crop.height)), HEIGHT), Image.LANCZOS)
            crop.save(OUT / f"{name}-{face.split('-')[0].removesuffix('Text').lower()}.png")
    print(sorted(p.name for p in OUT.glob("*.png")))


if __name__ == "__main__":
    main()
