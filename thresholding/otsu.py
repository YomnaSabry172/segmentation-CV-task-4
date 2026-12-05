# Owner: C — thresholding/otsu.py
# Otsu thresholding (2 classes, max between-class variance)
from __future__ import annotations

import numpy as np

from image_io import binarize, compute_histogram


def otsu_from_histogram(hist: np.ndarray) -> int:
    """Best Otsu threshold of a histogram.

    Loop t = 0..254 with running sums (q1 and Σ i·p(i) grow by one bin per step: the slides'
    recursion), σ²_B(t) = q1·q2·(μ1 − μ2)², return the t with the max. Works on ANY histogram
    (B's local.py calls it per block).

    Args:
        hist: (256,) pixel counts per gray level.
    Returns:
        T (int, 0..254).
    """
    h = np.asarray(hist, dtype=np.float64)
    total = h.sum()
    if total <= 0.0:
        return 0                                # guard empty histogram against 0 / 0

    p = h / total
    mu_T = float((np.arange(256) * p).sum())    # whole-image mean, computed once
    q1 = 0.0                                    # running fraction of pixels in class 1
    m1 = 0.0                                    # running Σ i·p(i) of class 1
    best_t, best_var = 0, -1.0

    for t in range(255):
        pt = float(p[t])
        q1 += pt                                # level t moves from class 2 into class 1
        m1 += t * pt
        q2 = 1.0 - q1
        # 1e-12 tolerance avoids dividing by tiny float rounding drift near 0 or 1
        if q1 <= 1e-12 or q2 <= 1e-12:
            continue
        mu1 = m1 / q1
        mu2 = (mu_T - m1) / q2
        var_b = q1 * q2 * (mu1 - mu2) ** 2
        if var_b > best_var:
            best_var, best_t = var_b, t
    return best_t


def otsu_threshold(gray: np.ndarray) -> tuple[int, np.ndarray]:
    """Otsu on a whole image: compute_histogram → otsu_from_histogram → binarize.

    Args:
        gray: (H, W) uint8.
    Returns:
        (T, binary) with binary (H, W) uint8 0/255.
    """
    T = otsu_from_histogram(compute_histogram(gray))
    return T, binarize(gray, T)


if __name__ == "__main__":
    import time

    from image_io import load_test_image, save_output, to_gray

    # 1) the 3×3 example from the slides: must give T = 1
    example = np.array([[0, 3, 2], [2, 0, 1], [4, 1, 2]], dtype=np.uint8)
    print(f"3x3 slide example: T = {otsu_from_histogram(compute_histogram(example))} (expected 1)")

    # 2) a real image
    gray = to_gray(load_test_image("mri"))
    t0 = time.perf_counter()
    T, binary = otsu_threshold(gray)
    dt = time.perf_counter() - t0
    print(f"MRI {gray.shape}: T = {T}, {dt:.4f} s, white = {(binary == 255).mean():.1%}")
    print("saved", save_output("otsu.png", binary))
