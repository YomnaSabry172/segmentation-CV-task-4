# Owner: B — thresholding/optimal.py
# Optimal (iterative) thresholding: T = midpoint of the two class means
from __future__ import annotations

import numpy as np

from image_io import binarize, compute_histogram


def optimal_from_histogram(hist: np.ndarray, T0: float | None = None, max_iter: int = 100) -> int:
    """Iterative threshold of a histogram: T = (μ_low + μ_high) / 2 until |ΔT| < 0.5.

    Works on the 256-bin histogram with cumulative sums built once, so each iteration costs
    2 lookups, not a pass over all pixels. Works on ANY histogram (local.py calls it per block).

    Args:
        hist: (256,) pixel counts per gray level.
        T0: first guess; None → histogram mean.
        max_iter: safety limit on iterations.
    Returns:
        T (int).
    """
    raise NotImplementedError("TODO (B): optimal_from_histogram")


def optimal_threshold(gray: np.ndarray, init: str = "corners", max_iter: int = 100) -> tuple[int, np.ndarray]:
    """Optimal thresholding of a whole image.

    init="corners": the 4 corner pixels are background (first guess). init="mean": T0 = mean(gray).
    compute_histogram → optimal_from_histogram(hist, T0) → binarize.

    Args:
        gray: (H, W) uint8.
        init: "corners" or "mean".
        max_iter: safety limit on iterations.
    Returns:
        (T, binary) with binary (H, W) uint8 0/255.
    """
    raise NotImplementedError("TODO (B): optimal_threshold")


if __name__ == "__main__":
    import time

    from image_io import load_test_image, save_output, to_gray

    gray = to_gray(load_test_image("mri"))
    for init in ("corners", "mean"):
        t0 = time.perf_counter()
        T, binary = optimal_threshold(gray, init=init)
        dt = time.perf_counter() - t0
        print(f"MRI {gray.shape}, init={init}: T = {T}, {dt:.4f} s, white = {(binary == 255).mean():.1%}")
        print("saved", save_output(f"optimal_{init}.png", binary))
