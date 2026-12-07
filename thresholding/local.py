# Owner: B — thresholding/local.py
# Local (block-wise) thresholding: a global method run on each block
from __future__ import annotations

import numpy as np

from image_io import binarize, compute_histogram
from thresholding.optimal import optimal_from_histogram
from thresholding.otsu import otsu_from_histogram
from thresholding.spectral import apply_classes, spectral_thresholds


def _thresholds(hist: np.ndarray, method: str) -> int | list[int]:
    """Find threshold(s) using the selected histogram-based method."""
    if method == "otsu":
        return otsu_from_histogram(hist)
    if method == "optimal":
        return optimal_from_histogram(hist)
    if method == "spectral":
        return spectral_thresholds(hist, 3)
    raise ValueError(f"Unknown method: {method}")


def _apply_thresholds(block: np.ndarray, thresholds: int | list[int], method: str) -> np.ndarray:
    """Apply one block's thresholds using the shared output conventions."""
    if method == "spectral":
        return apply_classes(block, thresholds)
    return binarize(block, thresholds)


def local_threshold(gray: np.ndarray, block_size: int = 64, method: str = "otsu",
                    min_std: float = 10.0) -> np.ndarray:
    """Threshold each block_size × block_size block with its own threshold(s).

    Per block: block histogram → threshold(s) with the chosen method:
      "otsu"     → otsu_from_histogram    → binarize
      "optimal"  → optimal_from_histogram (starts from the block mean) → binarize
      "spectral" → spectral_thresholds(hist, 3) → apply_classes
    Low-contrast block (std < min_std): use the GLOBAL threshold(s) of the same method
    (computed once on the whole image) for that block.

    Args:
        gray: (H, W) uint8.
        block_size: block side in pixels (edge blocks are smaller).
        method: "otsu", "optimal" or "spectral".
        min_std: blocks with a lower standard deviation use the global threshold(s).
    Returns:
        (H, W) uint8 (0/255, or 0/128/255 for spectral).
    """
    if gray.ndim != 2 or gray.dtype != np.uint8 or gray.size == 0:
        raise ValueError("gray must be a nonempty 2D uint8 image")
    if not isinstance(block_size, (int, np.integer)) or block_size < 1:
        raise ValueError("block_size must be a positive integer")
    if not np.isfinite(min_std) or min_std < 0:
        raise ValueError("min_std must be finite and nonnegative")

    global_th = _thresholds(compute_histogram(gray), method)
    out = np.zeros_like(gray, dtype=np.uint8)
    H, W = gray.shape
    for r in range(0, H, block_size):
        for c in range(0, W, block_size):
            block = gray[r:r + block_size, c:c + block_size]
            th = (global_th if block.std() < min_std
                  else _thresholds(compute_histogram(block), method))
            out[r:r + block_size, c:c + block_size] = _apply_thresholds(block, th, method)
    return out


if __name__ == "__main__":
    import time

    from image_io import load_test_image, save_output, to_gray

    gray = to_gray(load_test_image("test task 4 cv"))
    for method in ("otsu", "optimal", "spectral"):
        t0 = time.perf_counter()
        out = local_threshold(gray, block_size=64, method=method)
        dt = time.perf_counter() - t0
        print(f"MRI {gray.shape}, local {method}: {dt:.4f} s, values = {np.unique(out).tolist()}")
        print("saved", save_output(f"local_{method}.png", out))
