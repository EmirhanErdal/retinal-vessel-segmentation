"""Generate a synthetic colour fundus image and its ground-truth vessel mask.

The image is drawn from scratch (no real patient data): a circular aperture,
an orange-red retina with uneven illumination, a bright optic disc, a darker
macula and a tree of vessels growing out of the disc. Thick vessels get a
thin bright centre line to imitate the central light reflex.

    python scripts/make_synthetic_fundus.py --seed 7 -o samples/synthetic_fundus_1.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np


def grow_vessel(canvas, reflex, rng, x, y, angle, width, depth, center, radius):
    """Random walk that draws one vessel and recursively spawns branches."""
    length = rng.uniform(60, 140) * (1.0 if depth == 0 else 0.8)
    step = 4.0
    pts = [(x, y)]
    travelled = 0.0
    while travelled < length:
        angle += rng.normal(0, 0.12)
        x += np.cos(angle) * step
        y += np.sin(angle) * step
        travelled += step
        if np.hypot(x - center[0], y - center[1]) > radius - 4:
            break
        pts.append((x, y))
    pts_i = np.round(np.array(pts)).astype(np.int32)
    w = max(1, int(round(width)))
    cv2.polylines(canvas, [pts_i], False, 255, w, cv2.LINE_AA)
    if w >= 5:
        cv2.polylines(reflex, [pts_i], False, 255, 1, cv2.LINE_AA)

    if depth >= 4 or width < 1.5 or len(pts) < 5:
        return
    for sign in (-1, 1):
        if rng.random() < 0.85:
            grow_vessel(
                canvas,
                reflex,
                rng,
                x,
                y,
                angle + sign * rng.uniform(0.35, 0.8),
                width * rng.uniform(0.6, 0.8),
                depth + 1,
                center,
                radius,
            )


def make(size: int = 512, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    h = w = size
    center = (w // 2, h // 2)
    radius = int(size * 0.46)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)

    disc = (
        int(center[0] + radius * rng.uniform(0.3, 0.42) * rng.choice([-1, 1])),
        int(center[1] + rng.uniform(-20, 20)),
    )
    macula = (2 * center[0] - disc[0], center[1] + int(rng.uniform(-10, 10)))

    # Retina background: orange-red with illumination falling off to the rim.
    r = np.hypot(xx - center[0], yy - center[1]) / radius
    light = 1.0 - 0.45 * r**2
    light += 0.25 * np.exp(-((xx - disc[0]) ** 2 + (yy - disc[1]) ** 2) / (2 * (radius * 0.35) ** 2))
    light -= 0.25 * np.exp(-((xx - macula[0]) ** 2 + (yy - macula[1]) ** 2) / (2 * (radius * 0.12) ** 2))
    base = np.array([45, 95, 210], np.float32)  # BGR
    img = light[..., None] * base

    # Optic disc.
    d = np.hypot(xx - disc[0], yy - disc[1])
    disc_w = np.clip(1.2 - d / (radius * 0.13), 0, 1)[..., None]
    img = img * (1 - disc_w) + disc_w * np.array([150, 215, 245], np.float32)

    # Vessel tree from the optic disc.
    vessels = np.zeros((h, w), np.uint8)
    reflex = np.zeros((h, w), np.uint8)
    for k in range(6):
        a = k * np.pi / 3 + rng.uniform(-0.3, 0.3)
        grow_vessel(vessels, reflex, rng, disc[0], disc[1], a, rng.uniform(6, 8), 0, center, radius)

    v = cv2.GaussianBlur(vessels, (3, 3), 0).astype(np.float32)[..., None] / 255
    img = img * (1 - 0.45 * v) + 0.45 * v * np.array([30, 35, 110], np.float32)
    rf = cv2.GaussianBlur(reflex, (3, 3), 0).astype(np.float32)[..., None] / 255
    img = img + 0.25 * rf * 60

    img += rng.normal(0, 4, img.shape)
    img = cv2.GaussianBlur(np.clip(img, 0, 255).astype(np.uint8), (3, 3), 0)

    aperture = (r <= 1.0).astype(np.uint8)
    img[aperture == 0] = 0
    truth = np.where((vessels > 127) & (aperture > 0), 255, 0).astype(np.uint8)
    return img, truth


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("-o", "--output", type=Path, required=True, help="output image (.png)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--size", type=int, default=512)
    args = ap.parse_args()

    img, truth = make(args.size, args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(args.output), img)
    truth_path = args.output.with_name(args.output.stem + "_truth.png")
    cv2.imwrite(str(truth_path), truth)
    print(f"wrote {args.output} and {truth_path}")


if __name__ == "__main__":
    main()
