# Owner: C — thresholding/spectral.py
# Spectral (multi-Otsu) thresholding: 3 or 4 classes, max between-class variance
from __future__ import annotations

import numpy as np

from image_io import compute_histogram


def _class_scores(hist: np.ndarray) -> np.ndarray:
    """Build the 256×256 score table S[a, b] = w·(μ − μ_T)² for class gray levels a..b.

    Computed once from cumulative sums so every threshold split only adds table entries.

    Args:
        hist: (256,) pixel counts per gray level.
    Returns:
        (256, 256) float64 table where entry [a, b] is the between-class score of levels a..b.
    """
    h = np.asarray(hist, dtype=np.float64)
    total = h.sum()
    if total <= 0.0:
        return np.zeros((256, 256), dtype=np.float64)     # empty histogram → 0 scores without NaN

    p = h / total
    P = np.concatenate(([0.0], np.cumsum(p)))                    # P[k] = Σ p(i), i < k
    M = np.concatenate(([0.0], np.cumsum(np.arange(256) * p)))   # M[k] = Σ i·p(i), i < k
    mu_T = M[-1]                                                 # whole-image mean

    w = P[None, 1:] - P[:-1, None]                               # w[a, b] = weight of class a..b
    m = M[None, 1:] - M[:-1, None]                               # m[a, b] = Σ i·p(i) over a..b
    # w·(m/w − μ_T)² = (m − w·μ_T)² / w; ignore empty/degenerate entries (w <= 1e-12)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(w > 1e-12, (m - w * mu_T) ** 2 / w, 0.0)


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
    if n_classes not in (3, 4):
        raise ValueError("n_classes must be 3 or 4")

    S = _class_scores(hist)
    t = np.arange(255)                   # candidate thresholds 0..254 (last class gets <= 255)
    first = S[0, t]                      # first[i]  = score of class 0..i
    mid = S[t + 1][:, t]                 # mid[i, j] = score of class i+1..j
    last = S[t + 1, 255]                 # last[j]   = score of class j+1..255
    valid = t[None, :] > t[:, None]      # valid[i, j]: j > i (strictly increasing thresholds)

    if n_classes == 3:
        var_b = np.where(valid, first[:, None] + mid + last[None, :], -np.inf)
        t1, t2 = np.unravel_index(int(var_b.argmax()), var_b.shape)
        return [int(t1), int(t2)]

    # n_classes == 4: tail(t2, t3) doesn't depend on t1, so precompute it once
    tail = np.where(valid, mid + last[None, :], -np.inf)
    best_var = -1.0                      # < 0 so constant histograms (score 0) still update best
    best = [0, 1, 2]
    for t1 in range(253):                # t1 <= 252 so t1 < t2 < t3 <= 254 remains feasible
        var_b = first[t1] + mid[t1, t1 + 1:, None] + tail[t1 + 1:]
        idx = int(var_b.argmax())        # single scan of var_b gives both argmax and max value
        val = float(var_b.flat[idx])
        if val > best_var:
            best_var = val
            rel_t2, t3 = np.unravel_index(idx, var_b.shape)
            best = [int(t1), int(t1 + 1 + rel_t2), int(t3)]
    return best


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
    n = len(thresholds) + 1
    out = np.zeros_like(gray, dtype=np.uint8)            # class 0 → 0
    for k, t in enumerate(thresholds, start=1):          # ascending order overwrites higher classes
        out[gray > t] = round(k * 255 / (n - 1))
    return out


def spectral_threshold(gray: np.ndarray, n_classes: int = 3) -> tuple[list[int], np.ndarray]:
    """Spectral thresholding of a whole image: compute_histogram → spectral_thresholds → apply_classes.

    Args:
        gray: (H, W) uint8.
        n_classes: 3 or 4.
    Returns:
        (thresholds, classes image (H, W) uint8).
    """
    th = spectral_thresholds(compute_histogram(gray), n_classes)
    return th, apply_classes(gray, th)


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
