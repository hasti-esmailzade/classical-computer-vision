# Classical Computer Vision

[![CI](https://github.com/hasti-esmailzade/classical-computer-vision/actions/workflows/ci.yml/badge.svg)](https://github.com/hasti-esmailzade/classical-computer-vision/actions/workflows/ci.yml)

Selected implementations from a Fundamentals of Computer Vision course project. The focus is on classical methods and an end-to-end document scanner; course-provided assessment text, datasets, and evaluation outputs are excluded.

## Methods

- Multiscale edge and boundary detection with non-maximum suppression
- Edge-aware single-image super-resolution
- Cell counting using adaptive thresholding and morphology
- Illuminant estimation using Shades-of-Gray variants
- Document rectification using manual convolution, Sobel gradients, weighted Hough voting, homography estimation, perspective warping, and shadow correction

## Usage

```bash
python -m pip install -r requirements.txt
python document_scanner.py path/to/document.jpg scan.png
```

The reusable functions live in `vision_methods.py` and `document_scanner.py`. Images should be provided by the user. This extraction uses Pillow for image I/O and bicubic resizing, and SciPy for the shared Gaussian blur helper; the document scanner implements its core algorithm with NumPy. The original course evaluation pipeline is not included. No benchmark scores are claimed for this standalone packaging.

## Validation
Four unit tests cover all eight classical vision methods (shape, finite values, cell mask and illuminant normalization). All six regular original document photographs were processed successfully by the scanner CLI and produced readable PNG files. These checks establish execution, not quantitative benchmark accuracy. The separate known failure-case photograph was not included.

Run: `python -m unittest -v`.

## Reproducible demonstration
![Original synthetic document and rectified image](results/document-demo.svg)

On one synthetic document with known corners, unweighted Hough voting achieved 1.71 px corner RMSE; weighted voting and cleanup achieved 1.57 px. This is a diagnostic example, not a statistically meaningful benchmark. Reproduce with `python demo.py --output results`. [Raw metrics](results/demo-metrics.json).

## Robust fitting and advanced segmentation

Additional AI-assisted coursework implementations recovered from the original robust-fitting notebook: ordinary and total least squares, iterative multi-line RANSAC, gradient-guided Hough voting with peak suppression, multi-level Otsu thresholding, mean-shift segmentation (SciPy KD-tree and scikit-image Lab conversion), and marker-based watershed. See `robust_segmentation.py`. Synthetic validation covers six cases in `test_robust_segmentation.py`; five were executed locally, with the remaining mean-shift case assigned to CI. No original assignment assets or unverified benchmark results are distributed.
