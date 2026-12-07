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
    hist = np.asarray(hist, dtype=np.float64)
    if hist.shape != (256,) or not np.all(np.isfinite(hist)) or np.any(hist < 0):
        raise ValueError("hist must contain 256 finite nonnegative counts")
    if not isinstance(max_iter, (int, np.integer)) or max_iter < 1:
        raise ValueError("max_iter must be a positive integer")
    if T0 is not None and (not np.isfinite(T0) or not 0 <= T0 <= 255):
        raise ValueError("T0 must be between 0 and 255")

    levels = np.arange(256)
    cnt = np.cumsum(hist)
    mom = np.cumsum(levels * hist)
    N, total = cnt[-1], mom[-1]
    if N == 0:
        return 0

    T = total / N if T0 is None else float(T0)
    for _ in range(max_iter):
        t = int(T)
        n_low = cnt[t]
        n_high = N - n_low
        if n_low == 0 or n_high == 0:
            break
        mu_low = mom[t] / n_low
        mu_high = (total - mom[t]) / n_high
        T_new = (mu_low + mu_high) / 2
        delta = abs(T_new - T)
        T = T_new
        if delta < 0.5:
            break
    return int(round(T))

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
    if gray.ndim != 2 or gray.dtype != np.uint8 or gray.size == 0:
        raise ValueError("gray must be a nonempty 2D uint8 image")
    if init not in ("corners", "mean"):
        raise ValueError("init must be 'corners' or 'mean'")

    hist = compute_histogram(gray)
    T0 = None
    H, W = gray.shape
    if init == "corners" and H > 1 and W > 1 and gray.size > 4:
        corners = np.array([gray[0, 0], gray[0, -1],
                            gray[-1, 0], gray[-1, -1]], dtype=np.float64)
        rest_mean = (gray.sum(dtype=np.float64) - corners.sum()) / (gray.size - 4)
        T0 = (corners.mean() + rest_mean) / 2
    # Degenerate images use the mean instead of overlapping/missing corners.
    T = optimal_from_histogram(hist, T0, max_iter)
    return T, binarize(gray, T)


if __name__ == "__main__":
    import time

    from image_io import load_test_image, save_output, to_gray

    gray = to_gray(load_test_image("test task 4 cv"))
    for init in ("corners", "mean"):
        t0 = time.perf_counter()
        T, binary = optimal_threshold(gray, init=init)
        dt = time.perf_counter() - t0
        print(f"MRI {gray.shape}, init={init}: T = {T}, {dt:.4f} s, white = {(binary == 255).mean():.1%}")
        print("saved", save_output(f"optimal_{init}.png", binary))
