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


def spectral_thresholds(
    hist: np.ndarray,
    n_classes: int = 3
) -> list[int]:

    if not isinstance(n_classes, (int, np.integer)):
        raise ValueError("n_classes must be an integer")

    if not 2 <= n_classes <= 256:
        raise ValueError("n_classes must be between 2 and 256")

    # Reuse the existing class score matrix
    S = _class_scores(hist)

    L = 256

    # Dynamic programming tables
    best = np.full(
        (n_classes + 1, L), -np.inf
    )

    prev = np.full(
        (n_classes + 1, L), -1, dtype=int
    )

    # Base case: one class from intensity 0 to end
    best[1] = S[0]

    # Find the best partition for each number of classes
    for k in range(2, n_classes + 1):

        for end in range(k - 1, L):

            starts = np.arange(k - 1, end + 1)

            scores = (
                best[k - 1, starts - 1]
                + S[starts, end]
            )

            i = int(np.argmax(scores))

            best[k, end] = scores[i]
            prev[k, end] = starts[i] - 1

    # Recover the optimal thresholds
    thresholds = []
    end = L - 1

    for k in range(n_classes, 1, -1):

        end = int(prev[k, end])
        thresholds.append(end)

    return thresholds[::-1]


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
