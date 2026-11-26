"""Make a small synthetic dataset of shapes to train on without collecting any images.

    python make_demo_data.py && python train.py --data data/shapes --epochs 30
    python generate.py "generate me 50 circle pictures"

Subjects: circle, square, triangle, star, heart, diamond.
"""

import argparse
import math
import random
from pathlib import Path

from PIL import Image, ImageDraw

SHAPES = ["circle", "square", "triangle", "star", "heart", "diamond"]


def star_points(cx, cy, r):
    pts = []
    for i in range(10):
        radius = r if i % 2 == 0 else r * 0.45
        a = -math.pi / 2 + i * math.pi / 5
        pts.append((cx + radius * math.cos(a), cy + radius * math.sin(a)))
    return pts


def heart_points(cx, cy, r):
    # The classic heart curve, scaled so it fits in a box about 2r wide.
    pts = []
    for i in range(60):
        t = 2 * math.pi * i / 60
        x = 16 * math.sin(t) ** 3
        y = 13 * math.cos(t) - 5 * math.cos(2 * t) - 2 * math.cos(3 * t) - math.cos(4 * t)
        pts.append((cx + x * r / 16, cy - y * r / 16 + r * 0.1))
    return pts


def draw_shape(d, shape, cx, cy, r, fg):
    if shape == "circle":
        d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=fg)
    elif shape == "square":
        d.rectangle([cx - r, cy - r, cx + r, cy + r], fill=fg)
    elif shape == "triangle":
        d.polygon([(cx, cy - r), (cx - r, cy + r), (cx + r, cy + r)], fill=fg)
    elif shape == "star":
        d.polygon(star_points(cx, cy, r * 1.15), fill=fg)
    elif shape == "heart":
        d.polygon(heart_points(cx, cy, r), fill=fg)
    elif shape == "diamond":
        d.polygon([(cx, cy - r * 1.15), (cx + r * 0.8, cy), (cx, cy + r * 1.15), (cx - r * 0.8, cy)], fill=fg)


def main(out=Path("data/shapes"), per_class=500, size=32, seed=0):
    rng = random.Random(seed)
    for shape in SHAPES:
        folder = out / shape
        folder.mkdir(parents=True, exist_ok=True)
        for i in range(per_class):
            bg = tuple(rng.randint(0, 80) for _ in range(3))
            fg = tuple(rng.randint(120, 255) for _ in range(3))
            img = Image.new("RGB", (size, size), bg)
            d = ImageDraw.Draw(img)
            r = rng.randint(7, 12)
            cx, cy = rng.randint(r + 2, size - r - 2), rng.randint(r + 2, size - r - 2)
            draw_shape(d, shape, cx, cy, r, fg)
            img.save(folder / f"{i:04d}.png")
    print(f"Wrote {len(SHAPES) * per_class} images of {', '.join(SHAPES)} to {out}/")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, default=Path("data/shapes"))
    p.add_argument("--per-class", type=int, default=500)
    a = p.parse_args()
    main(a.out, a.per_class)
