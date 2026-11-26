"""Regenerate the Play store graphics from the iOS app icon.

    python3 android/AnyaTennis/store/make_graphics.py

Writes icon-512.png (32-bit PNG, 512x512) and feature-graphic-1024x500.png
(24-bit PNG, no alpha) next to this file. Needs Pillow and macOS's Avenir Next.
"""
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
SRC = REPO / "ios/AnyaTennis/AnyaTennis/Resources/Assets.xcassets/AppIcon.appiconset/AppIcon-1024.png"
FONT = "/System/Library/Fonts/Avenir Next.ttc"
YELLOW = (0xE8, 0xFF, 0x3D)  # --yellow in docs/legal.css
WHITE = (255, 255, 255)

icon = Image.open(SRC).convert("RGB")

# Play wants a full-bleed square 32-bit PNG; it applies its own corner mask.
icon.resize((512, 512), Image.LANCZOS).convert("RGBA").save(HERE / "icon-512.png", optimize=True)

fg = Image.new("RGB", (1024, 500), (0, 0, 0))
fg.paste(icon.resize((500, 500), Image.LANCZOS), (0, 0))
d = ImageDraw.Draw(fg)
title = ImageFont.truetype(FONT, 76, index=0)  # Bold
sub = ImageFont.truetype(FONT, 32, index=5)    # Medium
x = 530
d.text((x, 150), "Anya Tennis", font=title, fill=YELLOW)
d.text((x, 262), "Record the match.", font=sub, fill=WHITE)
d.text((x, 306), "Get a reel of every point.", font=sub, fill=WHITE)
fg.save(HERE / "feature-graphic-1024x500.png", optimize=True)
