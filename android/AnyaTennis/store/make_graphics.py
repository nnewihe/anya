"""Regenerate the Play store graphics from the iOS app icon.

    python3 android/AnyaTennis/store/make_graphics.py

Writes, next to this file:
  icon-512.png                  512x512, 32-bit PNG (Play app icon)
  feature-graphic-1024x500.png  1024x500, 24-bit PNG, no alpha (Play feature graphic)

Needs Pillow.

The feature graphic is built from the anyatennis.com hero poster
(www/anya-poster.png, 1024x1536 portrait): the logo over the trees on the
left, the player on clay on the right, blended where they meet. The light pole
and the top of the player's head sit inside the logo panel's rows, so they are
patched with neighbouring trees before it is scaled.

Feature graphic rules (Play Console, checked 2026-12-07): exactly 1024x500,
JPEG or 24-bit PNG with no alpha, max 15 MB. Play may crop the edges or
overlay a play button, so the logo and player stay clear of the edges; and
the listing metadata policy forbids price, promotion, ranking or "download
now" text in graphics.
"""
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
POSTER = REPO / "www/anya-poster.png"
SRC = REPO / "ios/AnyaTennis/AnyaTennis/Resources/Assets.xcassets/AppIcon.appiconset/AppIcon-1024.png"

W, H = 1024, 500


def icon_512() -> None:
    icon = Image.open(SRC).convert("RGB")
    # Play wants a full-bleed square 32-bit PNG; it applies its own corner mask.
    icon.resize((512, 512), Image.LANCZOS).convert("RGBA").save(HERE / "icon-512.png", optimize=True)


def feature_graphic() -> None:
    src = Image.open(POSTER).convert("RGB")
    top = 543  # poster rows above the player's head: the logo panel

    def feathered(dst, box, at, feather):
        """Paste poster region `box` at `at` with soft edges, so no seam shows."""
        patch = src.crop(box)
        w, h = patch.size
        m = Image.new("L", (w, h))
        m.putdata([int(255 * min(1, x / feather, (w - 1 - x) / feather,
                                 (y / feather if at[1] > 0 else 1),
                                 ((h - 1 - y) / feather if at[1] + h < top else 1)))
                   for y in range(h) for x in range(w)])
        dst.paste(patch, at, m)

    # Left: the logo over the trees, scaled so the 543 rows fill 500 px and
    # the logo is centred at x=262.
    trees = src.crop((0, 0, 1024, top))
    feathered(trees, (700, 0, 800, top), (770, 0), 22)        # light pole
    feathered(trees, (480, 480, 680, top), (660, 480), 24)    # top of the player's head
    ls = H / top
    left = trees.resize((round(1024 * ls), H), Image.LANCZOS)
    canvas = Image.new("RGB", (W, H))
    canvas.paste(left, (round(262 - 512 * ls), 0))

    # Right: head to shoes (rows 500..1380), flush with the right edge.
    y0, y1 = 500, 1380
    right = src.crop((0, y0, 1024, y1)).resize((round(1024 * H / (y1 - y0)), H), Image.LANCZOS)
    rx = W - right.width
    over = canvas.copy()
    over.paste(right, (rx, 0))

    # Smoothstep blend over 167 px at the panel's left edge.
    x0, x1 = rx + 8, rx + 175
    ramp = [int(255 * (lambda t: t * t * (3 - 2 * t))(min(1, max(0, (x - x0) / (x1 - x0))))) for x in range(W)]
    mask = Image.new("L", (W, H))
    mask.putdata(ramp * H)
    Image.composite(over, canvas, mask).convert("RGB").save(
        HERE / "feature-graphic-1024x500.png", optimize=True)


if __name__ == "__main__":
    icon_512()
    feature_graphic()
