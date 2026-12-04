"""Rebuild the figures in docs/ from the synthetic samples.

python scripts/make_docs_figures.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from retinal_vessels.pipeline import Params, dice, overlay, segment  # noqa: E402
from retinal_vessels.thresholds import METHODS  # noqa: E402

SAMPLES = sorted(p for p in (ROOT / "samples").glob("synthetic_fundus_*.png") if not p.stem.endswith("_truth"))
DOCS = ROOT / "docs"


def label(img: np.ndarray, text: str) -> np.ndarray:
    img = img if img.ndim == 3 else cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    bar = np.full((34, img.shape[1], 3), 255, np.uint8)
    cv2.putText(bar, text, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (30, 30, 30), 2, cv2.LINE_AA)
    return np.vstack([bar, img])


def hgap(h: int) -> np.ndarray:
    return np.full((h, 8, 3), 255, np.uint8)


def row(images: list[np.ndarray]) -> np.ndarray:
    out = [images[0]]
    for im in images[1:]:
        out += [hgap(im.shape[0]), im]
    return np.hstack(out)


def main() -> None:
    DOCS.mkdir(exist_ok=True)
    scores: dict[str, list[float]] = {}

    for path in SAMPLES:
        image = cv2.imread(str(path))
        truth = cv2.imread(str(path.with_name(path.stem + "_truth.png")), cv2.IMREAD_GRAYSCALE)
        result = segment(image)
        panel = row(
            [
                label(image, "input"),
                label(result.mask, "vessel mask"),
                label(overlay(image, result.mask), "overlay"),
            ]
        )
        cv2.imwrite(str(DOCS / f"{path.stem}_result.png"), panel)

        for method in sorted(METHODS):
            for channel in ("gray", "green"):
                r = segment(image, Params(threshold=method, channel=channel))
                scores.setdefault(f"{method}/{channel}", []).append(dice(r.mask, truth))

    # Intermediate steps for the first sample, two rows of four.
    image = cv2.imread(str(SAMPLES[0]))
    steps = segment(image).steps
    names = [
        ("1_gray", "1 grayscale"),
        ("3_inverted", "2 inverted"),
        ("4_reflex_removed", "3 reflex removed"),
        ("5_enhanced", "4 top/bottom-hat"),
        ("6_background_removed", "5 background removed"),
        ("7_line_filtered", "6 line openings"),
        ("8_thresholded", "7 threshold"),
        ("9_final", "8 clean-up"),
    ]
    tiles = [label(cv2.resize(steps[k], (256, 256), interpolation=cv2.INTER_AREA), t) for k, t in names]
    top, bottom = row(tiles[:4]), row(tiles[4:])
    sep = np.full((8, top.shape[1], 3), 255, np.uint8)
    cv2.imwrite(str(DOCS / "pipeline_steps.png"), np.vstack([top, sep, bottom]))

    print("| threshold | channel | mean Dice |")
    print("|---|---|---|")
    for key, vals in scores.items():
        method, channel = key.split("/")
        print(f"| {method} | {channel} | {np.mean(vals):.3f} |")


if __name__ == "__main__":
    main()
