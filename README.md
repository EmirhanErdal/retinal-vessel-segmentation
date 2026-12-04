# Retinal vessel segmentation

[![CI](https://github.com/EmirhanErdal/retinal-vessel-segmentation/actions/workflows/ci.yml/badge.svg)](https://github.com/EmirhanErdal/retinal-vessel-segmentation/actions/workflows/ci.yml)

A small, dependency-light Python tool that extracts blood vessels from a colour
fundus (retina) photograph using classical image processing: morphological
filtering followed by global thresholding. No training data or GPU is needed;
everything is OpenCV and NumPy.

![Input, vessel mask and overlay](docs/synthetic_fundus_1_result.png)

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python -m retinal_vessels samples/synthetic_fundus_1.png -o output --panel --steps
```

This writes to `output/`:

| File | Content |
|---|---|
| `<name>_mask.png` | binary vessel mask (vessel = 255) |
| `<name>_overlay.png` | the mask drawn in green over the input |
| `<name>_panel.png` | input, mask and overlay side by side (`--panel`) |
| `<name>_steps/` | every intermediate image and the grey-level histogram (`--steps`) |

Useful options:

```text
--threshold {entropy,fuzzy,multilevel,otsu}   threshold method (default: otsu)
--channel {gray,green}                         work on the grayscale image or the green channel
--disk-size 21                                 disk structuring element size
--line-length 21                               line structuring element length
--min-area 40                                  smallest connected component that is kept
--truth mask.png                               print the Dice score against a reference mask
```

Run `python -m retinal_vessels --help` for the full list. `pip install .` also
installs a `retinal-vessels` command.

## How it works

![Intermediate steps](docs/pipeline_steps.png)

1. **Grayscale.** The colour image is converted to grayscale (or, with
   `--channel green`, the green channel is used, where vessels usually have the
   best contrast). The circular camera aperture is detected so the black border
   is ignored in all later steps. With `--steps` the grey-level histogram is
   also saved.
2. **Inversion.** Vessels are darker than the retina, so the image is inverted
   (`255 - g`) to make them bright structures on a dark background.
3. **Central reflex removal.** Large vessels often show a thin bright line along
   their centre (light reflected by the vessel wall). After inversion this line
   is a thin dark gap inside a bright vessel; a small morphological closing
   fills it.
4. **Contrast enhancement.** `g + top-hat(g) - bottom-hat(g)` with a 21 px disk.
   The top-hat keeps bright details smaller than the disk (vessels), the
   bottom-hat keeps small dark details; adding one and subtracting the other
   stretches local contrast.
5. **Background removal.** A morphological opening with the same disk removes
   the vessels and leaves only the slowly varying background (uneven
   illumination, optic disc halo). Subtracting it (a white top-hat) leaves the
   vessel network.
6. **Line openings.** The image is opened with a 21 px line structuring element
   at 12 orientations and the maximum is taken. A pixel survives only if a line
   segment fits inside a bright structure in some direction, which keeps
   elongated vessels and removes small round spots and noise.
7. **Thresholding.** A single global threshold is computed from the histogram of
   the pixels inside the aperture. Four methods are available:
   - `otsu`: maximises the between-class variance (default),
   - `entropy`: Kapur's maximum entropy method,
   - `fuzzy`: Huang's fuzzy thresholding, minimising the fuzziness of the
     class memberships,
   - `multilevel`: three-class Otsu, keeping the brightest class.
8. **Clean-up.** Connected component analysis removes objects smaller than
   `--min-area` pixels, then small holes inside vessels are filled.

### Results on the sample images

The `samples/` folder contains two **synthetic** fundus images and their
ground-truth masks. They are drawn by `scripts/make_synthetic_fundus.py`
(aperture, uneven illumination, optic disc, macula, branching vessels with a
central reflex and noise), so the repository holds no real patient data.

![Second sample](docs/synthetic_fundus_2_result.png)

Mean Dice score over the two synthetic samples, as printed by
`scripts/make_docs_figures.py`:

| Threshold | Grayscale | Green channel |
|---|---|---|
| otsu | 0.820 | 0.892 |
| entropy | 0.788 | 0.443 |
| fuzzy | 0.576 | 0.727 |
| multilevel | 0.639 | 0.398 |

These numbers only show that the pipeline works end to end on images whose
answer is known. Synthetic vessels are cleaner than real ones, so they say
nothing about accuracy on clinical images. Thin, faint vessels near the rim of
the aperture are the main thing the method misses.

To try real images, public datasets such as DRIVE or STARE can be downloaded
from their official sites (check each dataset's terms) and passed to the CLI;
their manual annotations work with `--truth`.

## Project layout

```text
retinal_vessels/
  pipeline.py      the segmentation steps, overlay and Dice helpers
  thresholds.py    otsu, max entropy, fuzzy and multilevel thresholds
  cli.py           argparse command line interface
scripts/
  make_synthetic_fundus.py   draws a synthetic fundus image + ground truth
  make_docs_figures.py       regenerates the images in docs/ and the table above
samples/           synthetic input images and their ground-truth masks
docs/              result figures used in this README
tests/             pytest tests (thresholds, pipeline, CLI)
slides/            course presentations (Turkish)
```

## Development

```bash
pip install -r requirements-dev.txt
ruff check . && ruff format --check .
pytest
```

GitHub Actions runs the same lint and test steps on every push.

## Slides

The project started as an image processing assignment at university. The
original script covered the first steps (grayscale conversion, histogram,
inversion); the morphological enhancement, thresholding and clean-up follow
the method described in the presentation and were rewritten here as a
reusable module. The presentations from the same course are kept in
[`slides/`](slides) (in Turkish):

| File | Topic |
|---|---|
| [`retinal-vessel-extraction-morphological-thresholding.pptx`](slides/retinal-vessel-extraction-morphological-thresholding.pptx) | Retinal vessel extraction with a threshold-based morphological method: top-hat / bottom-hat enhancement and a comparison of multi-level, fuzzy and maximum entropy thresholding. The last part of the deck reviews a paper on detecting and classifying hazelnuts with image processing and clustering. |
| [`bread-texture-analysis.pptx`](slides/bread-texture-analysis.pptx) | Bread texture (pore) analysis with image processing: histogram stretching and equalisation, Otsu thresholding, connected component labelling and a MATLAB GUI. |
| [`cherry-size-classification.pptx`](slides/cherry-size-classification.pptx) | Classifying cherries by size with image processing in MATLAB: binarisation, noise removal, boundary tracing and area-based classes. |
