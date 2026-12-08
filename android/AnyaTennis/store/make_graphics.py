"""Regenerate the Play store graphics from the iOS app icon.

    python3 android/AnyaTennis/store/make_graphics.py

Writes, next to this file:
  icon-512.png                  512x512, 32-bit PNG (Play app icon)
  feature-graphic-1024x500.png  1024x500, 24-bit PNG, no alpha (Play feature graphic)

Needs Pillow and macOS's Avenir Next.

Feature graphic rules (Play Console, checked 2026-12-07): exactly 1024x500,
JPEG or 24-bit PNG with no alpha, max 15 MB. Play may crop it or overlay a
play button, so nothing important sits near the edges; and the listing
metadata policy forbids price, promotion, ranking or "download now" text in
graphics -- so no "free trial" here. The icon is shown next to it anyway,
which is why this shows the product (the camera's view, and the reel cut from
it) instead of repeating the icon.
"""
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
SRC = REPO / "ios/AnyaTennis/AnyaTennis/Resources/Assets.xcassets/AppIcon.appiconset/AppIcon-1024.png"
FONT = "/System/Library/Fonts/Avenir Next.ttc"
YELLOW = (0xE8, 0xFF, 0x3D)  # --yellow in docs/legal.css
WHITE = (255, 255, 255)
GREY = (0x9A, 0x9A, 0x9A)
DIM = (0x3A, 0x3A, 0x3A)
BG = (0, 0, 0)

W, H = 1024, 500
S = 3  # supersample: draw at 3x, downsample for smooth lines


def icon_512() -> None:
    icon = Image.open(SRC).convert("RGB")
    # Play wants a full-bleed square 32-bit PNG; it applies its own corner mask.
    icon.resize((512, 512), Image.LANCZOS).convert("RGBA").save(HERE / "icon-512.png", optimize=True)


def lerp(a, b, t):
    return (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t)


def feature_graphic() -> None:
    img = Image.new("RGB", (W * S, H * S), BG)
    d = ImageDraw.Draw(img)

    def p(x, y):
        return (x * S, y * S)

    def line(a, b, fill, w):
        d.line([p(*a), p(*b)], fill=fill, width=max(1, round(w * S)))

    # --- Left: words ------------------------------------------------------
    title = ImageFont.truetype(FONT, 66 * S, index=0)   # Bold
    sub = ImageFont.truetype(FONT, 27 * S, index=5)     # Medium
    small = ImageFont.truetype(FONT, 15 * S, index=5)
    x0 = 64
    d.text(p(x0, 138), "Anya Tennis", font=title, fill=YELLOW)
    d.text(p(x0, 236), "Record the match.", font=sub, fill=WHITE)
    d.text(p(x0, 274), "Get a reel of every point.", font=sub, fill=WHITE)
    d.text(p(x0, 340), "iPhone  ·  Android  ·  Mac  ·  Windows", font=small, fill=GREY)

    # --- Right: the camera's view, framed like the app's viewfinder --------
    fx0, fy0, fx1, fy1 = 548, 56, 968, 334   # viewfinder frame
    cx = (fx0 + fx1) / 2

    # Court from behind the baseline, in perspective. Near baseline wide and
    # low, far baseline narrow and high: the view the app is built for.
    nl, nr, ny = (582, 306), (934, 306), 306
    fl, fr, fy = (668, 112), (848, 112), 112
    court = YELLOW
    line(nl, nr, court, 2.2)                     # near baseline
    line(fl, fr, court, 1.6)                     # far baseline
    line(nl, fl, court, 2.0)                     # doubles sidelines
    line(nr, fr, court, 2.0)
    # singles sidelines: 4.5 ft in from 36 ft wide = 0.125 of the width
    for t in (0.125, 0.875):
        line(lerp(nl, nr, t), lerp(fl, fr, t), court, 1.4)
    # net (mid-court in depth, drawn a little high for perspective)
    netl, netr = lerp(nl, fl, 0.62), lerp(nr, fr, 0.62)
    line(netl, netr, WHITE, 2.4)
    # service lines: 21 ft from the net on each side of a 39 ft half-court
    for depth in (0.62 - 0.62 * 21 / 39 * 0.86, 0.62 + 0.38 * 21 / 39):
        a = lerp(lerp(nl, fl, depth), lerp(nr, fr, depth), 0.125)
        b = lerp(lerp(nl, fl, depth), lerp(nr, fr, depth), 0.875)
        line(a, b, court, 1.2)
    # centre service line between the two service lines
    near_svc = 0.62 - 0.62 * 21 / 39 * 0.86
    far_svc = 0.62 + 0.38 * 21 / 39
    line(lerp(lerp(nl, fl, near_svc), lerp(nr, fr, near_svc), 0.5),
         lerp(lerp(nl, fl, far_svc), lerp(nr, fr, far_svc), 0.5), court, 1.2)

    # Players: the near server, tracked with a box as the app does, mid-toss
    # behind the baseline; the far returner small and waiting.
    def player(x, y, h, boxed, serving):
        lw = max(1.6, h * 0.075)
        head_r = h * 0.085
        hip = (x, y - h * 0.46)
        neck = (x, y - h * 0.80)
        d.ellipse([p(x - head_r, y - h), p(x + head_r, y - h + 2 * head_r)], fill=WHITE)
        line(neck, hip, WHITE, lw * 1.5)                                   # torso
        line(hip, (x - h * 0.13, y), WHITE, lw)                            # legs
        line(hip, (x + h * 0.11, y), WHITE, lw)
        if serving:
            toss = (x - h * 0.10, y - h * 1.06)                            # tossing arm up
            line(neck, toss, WHITE, lw)
            elbow = (x + h * 0.22, y - h * 0.86)                           # racquet arm cocked
            hand = (x + h * 0.20, y - h * 1.02)
            line(neck, elbow, WHITE, lw)
            line(elbow, hand, WHITE, lw)
            rx, ry = hand[0] + h * 0.02, hand[1] - h * 0.17
            d.ellipse([p(rx - h * 0.07, ry - h * 0.10), p(rx + h * 0.07, ry + h * 0.10)],
                      outline=WHITE, width=max(1, round(lw * 0.7 * S)))
        else:
            line(neck, (x - h * 0.2, y - h * 0.5), WHITE, lw)
            line(neck, (x + h * 0.2, y - h * 0.5), WHITE, lw)
        if boxed:
            bx0, by0, bx1, by1 = x - h * 0.34, y - h * 1.30, x + h * 0.40, y + h * 0.06
            for (ax, ay), (bx2, by2) in [((bx0, by0), (bx1, by0)), ((bx1, by0), (bx1, by1)),
                                         ((bx1, by1), (bx0, by1)), ((bx0, by1), (bx0, by0))]:
                line((ax, ay), (bx2, by2), YELLOW, 1.3)

    player(742, 118, 22, False, False)   # far returner, just behind the far baseline
    player(800, 318, 62, True, True)     # near server, just behind the near baseline

    # Ball mid-toss above the server, with a short trace.
    bx, by = 794, 224
    for i, a in enumerate((0.25, 0.45, 0.7)):
        r = 2.2 + i * 0.6
        yy = by + (3 - i) * 13
        c = tuple(int(v * a) for v in YELLOW)
        d.ellipse([p(bx - r, yy - r), p(bx + r, yy + r)], fill=c)
    d.ellipse([p(bx - 5, by - 5), p(bx + 5, by + 5)], fill=YELLOW)

    # Viewfinder corner brackets + centre ticks, as in the icon.
    L = 34
    for (x, y, sx, sy) in [(fx0, fy0, 1, 1), (fx1, fy0, -1, 1), (fx0, fy1, 1, -1), (fx1, fy1, -1, -1)]:
        line((x, y), (x + sx * L, y), YELLOW, 3.2)
        line((x, y), (x, y + sy * L), YELLOW, 3.2)
    line((cx, fy0 - 10), (cx, fy0 + 6), YELLOW, 1.6)
    line((cx, fy1 - 6), (cx, fy1 + 10), YELLOW, 1.6)

    # --- Timeline under the view: points kept, dead time cut ---------------
    ty, th = 372, 22
    segs = [(0.00, 0.07, False), (0.07, 0.16, True), (0.16, 0.27, False), (0.27, 0.33, True),
            (0.33, 0.46, False), (0.46, 0.58, True), (0.58, 0.70, False), (0.70, 0.76, True),
            (0.76, 0.88, False), (0.88, 0.97, True), (0.97, 1.00, False)]
    span = fx1 - fx0
    for a, b, keep in segs:
        x_a, x_b = fx0 + a * span, fx0 + b * span
        if keep:
            d.rounded_rectangle([p(x_a + 1.5, ty), p(x_b - 1.5, ty + th)], radius=4 * S, fill=YELLOW)
        else:
            d.rounded_rectangle([p(x_a + 1.5, ty + th * 0.35), p(x_b - 1.5, ty + th * 0.65)],
                                radius=2 * S, fill=DIM)
    lab = ImageFont.truetype(FONT, 14 * S, index=5)
    d.text(p(fx0, ty + th + 14), "Points kept", font=lab, fill=YELLOW)
    t = "Walking around and ball-collecting cut"
    tw = d.textlength(t, font=lab) / S
    d.text(p(fx1 - tw, ty + th + 14), t, font=lab, fill=GREY)

    out = img.resize((W, H), Image.LANCZOS).convert("RGB")
    out.save(HERE / "feature-graphic-1024x500.png", optimize=True)


if __name__ == "__main__":
    icon_512()
    feature_graphic()
