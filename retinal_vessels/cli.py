"""Command line interface: fundus image in, vessel mask and overlay out."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

from .pipeline import Params, dice, histogram_plot, overlay, segment
from .thresholds import METHODS


def build_parser() -> argparse.ArgumentParser:
    d = Params()
    ap = argparse.ArgumentParser(
        prog="retinal-vessels",
        description="Segment blood vessels in a colour fundus image with morphology and thresholding.",
    )
    ap.add_argument("image", type=Path, help="input fundus image")
    ap.add_argument(
        "-o", "--out-dir", type=Path, default=Path("output"), help="where to write results (default: output/)"
    )
    ap.add_argument(
        "--threshold", choices=sorted(METHODS), default=d.threshold, help=f"threshold method (default: {d.threshold})"
    )
    ap.add_argument("--channel", choices=["gray", "green"], default=d.channel, help="input channel (default: gray)")
    ap.add_argument(
        "--disk-size", type=int, default=d.disk_size, help=f"disk structuring element size (default: {d.disk_size})"
    )
    ap.add_argument(
        "--line-length",
        type=int,
        default=d.line_length,
        help=f"line structuring element length (default: {d.line_length})",
    )
    ap.add_argument(
        "--min-area", type=int, default=d.min_area, help=f"smallest component kept, in pixels (default: {d.min_area})"
    )
    ap.add_argument("--truth", type=Path, help="optional ground-truth mask; prints the Dice score")
    ap.add_argument("--steps", action="store_true", help="also save every intermediate image and the histogram")
    ap.add_argument("--panel", action="store_true", help="also save input | mask | overlay side by side")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    image = cv2.imread(str(args.image), cv2.IMREAD_COLOR)
    if image is None:
        print(f"error: cannot read image {args.image}", file=sys.stderr)
        return 2

    params = Params(
        channel=args.channel,
        disk_size=args.disk_size,
        line_length=args.line_length,
        threshold=args.threshold,
        min_area=args.min_area,
    )
    result = segment(image, params)

    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    stem = args.image.stem
    over = overlay(image, result.mask)
    cv2.imwrite(str(out / f"{stem}_mask.png"), result.mask)
    cv2.imwrite(str(out / f"{stem}_overlay.png"), over)

    if args.panel:
        mask_bgr = cv2.cvtColor(result.mask, cv2.COLOR_GRAY2BGR)
        gap = np.full((image.shape[0], 8, 3), 255, np.uint8)
        cv2.imwrite(str(out / f"{stem}_panel.png"), np.hstack([image, gap, mask_bgr, gap, over]))

    if args.steps:
        steps_dir = out / f"{stem}_steps"
        steps_dir.mkdir(exist_ok=True)
        for name, img in result.steps.items():
            cv2.imwrite(str(steps_dir / f"{name}.png"), img)
        cv2.imwrite(str(steps_dir / "histogram.png"), histogram_plot(result.steps["1_gray"]))

    print(f"threshold ({params.threshold}): {result.threshold}")
    print(f"vessel pixels: {int((result.mask > 0).sum())}")
    if args.truth:
        truth = cv2.imread(str(args.truth), cv2.IMREAD_GRAYSCALE)
        if truth is None:
            print(f"error: cannot read ground truth {args.truth}", file=sys.stderr)
            return 2
        print(f"dice vs ground truth: {dice(result.mask, truth):.3f}")
    print(f"results written to {out}")
    return 0
