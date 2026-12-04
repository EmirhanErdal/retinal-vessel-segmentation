"""Threshold-based morphological retinal vessel segmentation.

The pipeline works on a colour fundus photograph and returns a binary vessel
mask. Each stage is a small function so the intermediate images can be saved
and inspected (see ``segment`` and the ``--steps`` CLI flag).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from .thresholds import METHODS


@dataclass
class Params:
    channel: str = "gray"  # "gray" or "green"
    reflex_size: int = 3  # closing that removes the central light reflex
    disk_size: int = 21  # disk structuring element (top-hat / bottom-hat)
    line_length: int = 21  # line structuring element (orientation filter)
    line_angles: int = 12  # number of line orientations in [0, 180)
    threshold: str = "otsu"  # one of thresholds.METHODS
    min_area: int = 40  # connected components smaller than this are removed
    max_hole: int = 20  # holes smaller than this are filled


@dataclass
class Result:
    mask: np.ndarray  # uint8, 0 / 255
    threshold: int
    steps: dict[str, np.ndarray] = field(default_factory=dict)


def disk(size: int) -> np.ndarray:
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))


def line(length: int, angle_deg: float) -> np.ndarray:
    """Flat line structuring element of the given length and orientation."""
    k = np.zeros((length, length), np.uint8)
    c = (length - 1) / 2.0
    dx = np.cos(np.deg2rad(angle_deg)) * c
    dy = -np.sin(np.deg2rad(angle_deg)) * c
    p0 = (int(round(c - dx)), int(round(c - dy)))
    p1 = (int(round(c + dx)), int(round(c + dy)))
    cv2.line(k, p0, p1, 1, 1)
    return k


def to_gray(image: np.ndarray, channel: str = "gray") -> np.ndarray:
    if image.ndim == 2:
        return image
    if channel == "green":
        return image[:, :, 1].copy()
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def field_of_view(gray: np.ndarray, level: int = 20) -> np.ndarray:
    """Mask of the circular camera aperture (the dark border is excluded)."""
    _, fov = cv2.threshold(gray, level, 255, cv2.THRESH_BINARY)
    fov = cv2.morphologyEx(fov, cv2.MORPH_OPEN, disk(5))
    return cv2.erode(fov, disk(9))


def invert(gray: np.ndarray) -> np.ndarray:
    """Vessels are darker than the background; inverting makes them bright."""
    return 255 - gray


def enhance_contrast(img: np.ndarray, size: int) -> np.ndarray:
    """g + top-hat(g) - bottom-hat(g) with a disk structuring element.

    The top-hat keeps bright details smaller than the disk (the vessels after
    inversion), the bottom-hat keeps small dark details; adding the first and
    subtracting the second stretches the local contrast.
    """
    se = disk(size)
    tophat = cv2.morphologyEx(img, cv2.MORPH_TOPHAT, se)
    blackhat = cv2.morphologyEx(img, cv2.MORPH_BLACKHAT, se)
    out = img.astype(np.int16) + tophat - blackhat
    return np.clip(out, 0, 255).astype(np.uint8)


def remove_background(img: np.ndarray, size: int) -> np.ndarray:
    """Subtract a morphological opening with a disk (white top-hat).

    Vessels are narrower than the disk, so the opening contains only the
    slowly varying background (illumination, optic disc halo).
    """
    return cv2.morphologyEx(img, cv2.MORPH_TOPHAT, disk(size))


def line_filter(img: np.ndarray, length: int, angles: int) -> np.ndarray:
    """Supremum of openings with rotated line structuring elements.

    A pixel survives if a line of ``length`` pixels in some direction fits
    inside the bright structure, which keeps elongated vessels and drops
    small round spots and noise.
    """
    out = np.zeros_like(img)
    for a in np.linspace(0, 180, angles, endpoint=False):
        out = np.maximum(out, cv2.morphologyEx(img, cv2.MORPH_OPEN, line(length, a)))
    return out


def threshold(img: np.ndarray, fov: np.ndarray, method: str) -> tuple[np.ndarray, int]:
    if method not in METHODS:
        raise ValueError(f"unknown threshold method {method!r}, choose from {sorted(METHODS)}")
    t = METHODS[method](img[fov > 0])
    mask = np.where((img > t) & (fov > 0), 255, 0).astype(np.uint8)
    return mask, t


def remove_small_objects(mask: np.ndarray, min_area: int) -> np.ndarray:
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    keep = np.zeros(n, bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_area
    return np.where(keep[labels], 255, 0).astype(np.uint8)


def fill_small_holes(mask: np.ndarray, max_hole: int) -> np.ndarray:
    holes = cv2.bitwise_not(mask)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(holes, connectivity=4)
    small = np.zeros(n, bool)
    small[1:] = stats[1:, cv2.CC_STAT_AREA] < max_hole
    out = mask.copy()
    out[small[labels]] = 255
    return out


def segment(image: np.ndarray, params: Params | None = None) -> Result:
    p = params or Params()
    steps: dict[str, np.ndarray] = {}

    gray = to_gray(image, p.channel)
    steps["1_gray"] = gray
    fov = field_of_view(to_gray(image, "gray"))
    steps["2_fov"] = fov

    inv = invert(gray)
    inv[fov == 0] = 0
    steps["3_inverted"] = inv

    smooth = cv2.morphologyEx(inv, cv2.MORPH_CLOSE, disk(p.reflex_size))
    steps["4_reflex_removed"] = smooth

    enhanced = enhance_contrast(smooth, p.disk_size)
    steps["5_enhanced"] = enhanced

    vessels = remove_background(enhanced, p.disk_size)
    vessels[fov == 0] = 0
    steps["6_background_removed"] = vessels

    linear = line_filter(vessels, p.line_length, p.line_angles)
    linear = cv2.normalize(linear, None, 0, 255, cv2.NORM_MINMAX)
    steps["7_line_filtered"] = linear

    mask, t = threshold(linear, fov, p.threshold)
    steps["8_thresholded"] = mask

    mask = remove_small_objects(mask, p.min_area)
    mask = fill_small_holes(mask, p.max_hole)
    steps["9_final"] = mask

    return Result(mask=mask, threshold=t, steps=steps)


def overlay(image: np.ndarray, mask: np.ndarray, color=(0, 255, 0), alpha: float = 0.6) -> np.ndarray:
    """Draw the mask on top of the colour image."""
    base = image if image.ndim == 3 else cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    tint = np.zeros_like(base)
    tint[:] = color
    blended = cv2.addWeighted(base, 1 - alpha, tint, alpha, 0)
    out = base.copy()
    out[mask > 0] = blended[mask > 0]
    return out


def histogram_plot(gray: np.ndarray, width: int = 512, height: int = 200) -> np.ndarray:
    """Grey-level histogram drawn as an image (no plotting library needed)."""
    hist = np.bincount(gray.ravel(), minlength=256).astype(np.float64)
    hist[0] = 0  # the black border outside the aperture dominates otherwise
    hist /= max(hist.max(), 1)
    img = np.full((height, width, 3), 255, np.uint8)
    bar = width / 256
    for i, v in enumerate(hist):
        x0, x1 = int(i * bar), int((i + 1) * bar)
        cv2.rectangle(img, (x0, height - 1), (x1, height - 1 - int(v * (height - 10))), (80, 80, 80), -1)
    return img


def dice(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a > 0, b > 0
    denom = a.sum() + b.sum()
    return 1.0 if denom == 0 else 2.0 * np.logical_and(a, b).sum() / denom
