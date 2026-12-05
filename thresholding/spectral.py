# Owner: C — thresholding/spectral.py
# Spectral (multi-Otsu) thresholding: 3 or 4 classes, max between-class variance
from __future__ import annotations

import numpy as np

from image_io import compute_histogram


def spectral_thresholds(hist: np.ndarray, n_classes: int = 3) -> list[int]:
    """Multi-Otsu thresholds of a histogram.

    Maximize σ²_B = Σ w_k(μ_k − μ_T)² over t1 < t2 (3 classes) or t1 < t2 < t3 (4 classes).
    BOTH 3 and 4 are required. The score of every possible class [a..b] is computed once in a
    table; each threshold combination then just adds table entries. Works on ANY histogram
    (B's local.py calls it per block).

    Args:
        hist: (256,) pixel counts per gray level.
        n_classes: 3 or 4.
    Returns:
        Increasing thresholds: [t1, t2] or [t1, t2, t3].
    Raises:
        ValueError: n_classes is not 3 or 4.
    """
    raise NotImplementedError("TODO (C): spectral_thresholds")


def apply_classes(gray: np.ndarray, thresholds: list[int]) -> np.ndarray:
    """Map every pixel to its class gray value.

    Class k (0..n−1, n = len(thresholds) + 1) → round(k*255/(n−1)):
    3 classes → 0/128/255, 4 classes → 0/85/170/255.

    Args:
        gray: (H, W) uint8.
        thresholds: increasing thresholds; class k = (thresholds[k−1], thresholds[k]].
    Returns:
        (H, W) uint8.
    """
    raise NotImplementedError("TODO (C): apply_classes")


def spectral_threshold(gray: np.ndarray, n_classes: int = 3) -> tuple[list[int], np.ndarray]:
    """Spectral thresholding of a whole image: compute_histogram → spectral_thresholds → apply_classes.

    Args:
        gray: (H, W) uint8.
        n_classes: 3 or 4.
    Returns:
        (thresholds, classes image (H, W) uint8).
    """
    raise NotImplementedError("TODO (C): spectral_threshold")


if __name__ == "__main__":
    import time

    from image_io import load_test_image, save_output, to_gray

    gray = to_gray(load_test_image("mri"))
    for n in (3, 4):
        t0 = time.perf_counter()
        th, out = spectral_threshold(gray, n)
        dt = time.perf_counter() - t0
        print(f"MRI {gray.shape}, {n} classes: thresholds = {th}, {dt:.4f} s, values = {np.unique(out).tolist()}")
        print("saved", save_output(f"spectral_{n}.png", out))
