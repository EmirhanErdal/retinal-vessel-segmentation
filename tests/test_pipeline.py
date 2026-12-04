import importlib.util
from pathlib import Path

import cv2
import numpy as np
import pytest

from retinal_vessels.cli import main
from retinal_vessels.pipeline import Params, dice, segment
from retinal_vessels.thresholds import METHODS

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "samples" / "synthetic_fundus_1.png"
TRUTH = ROOT / "samples" / "synthetic_fundus_1_truth.png"


def load_generator():
    spec = importlib.util.spec_from_file_location("gen", ROOT / "scripts" / "make_synthetic_fundus.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("method", sorted(METHODS))
def test_threshold_separates_two_populations(method):
    rng = np.random.default_rng(0)
    values = np.concatenate([rng.normal(60, 8, 5000), rng.normal(190, 8, 1000)])
    values = np.clip(values, 0, 255).astype(np.uint8)
    t = METHODS[method](values)
    assert 60 < t < 190


def test_segment_returns_binary_mask_of_same_size():
    image = cv2.imread(str(SAMPLE))
    result = segment(image)
    assert result.mask.shape == image.shape[:2]
    assert set(np.unique(result.mask)) <= {0, 255}
    assert (result.mask > 0).any()


def test_segment_matches_synthetic_ground_truth():
    image = cv2.imread(str(SAMPLE))
    truth = cv2.imread(str(TRUTH), cv2.IMREAD_GRAYSCALE)
    assert dice(segment(image).mask, truth) > 0.7


def test_freshly_generated_image():
    img, truth = load_generator().make(size=384, seed=42)
    mask = segment(img, Params(channel="green")).mask
    assert dice(mask, truth) > 0.6


def test_cli_writes_outputs(tmp_path):
    assert main([str(SAMPLE), "-o", str(tmp_path), "--panel", "--steps"]) == 0
    stem = SAMPLE.stem
    for name in (f"{stem}_mask.png", f"{stem}_overlay.png", f"{stem}_panel.png", f"{stem}_steps/histogram.png"):
        assert (tmp_path / name).exists(), name


def test_cli_rejects_missing_file(tmp_path):
    assert main([str(tmp_path / "nope.png"), "-o", str(tmp_path)]) == 2
