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


def local_threshold(
    gray: np.ndarray,
    block_size: int = 64,
    method: str = "otsu",
    min_std: float = 10.0,
    *,
    return_details: bool = False
) -> np.ndarray | tuple[np.ndarray, np.ndarray, np.ndarray]:

    if gray.ndim != 2 or gray.dtype != np.uint8 or gray.size == 0:
        raise ValueError("gray must be a nonempty 2D uint8 image")

    if not isinstance(block_size, (int, np.integer)) or block_size < 1:
        raise ValueError("block_size must be a positive integer")

    if not np.isfinite(min_std) or min_std < 0:
        raise ValueError("min_std must be finite and nonnegative")

    global_th = _thresholds(compute_histogram(gray), method)

    out = np.zeros_like(gray, dtype=np.uint8)

    H, W = gray.shape

    # Number of block rows and columns
    rows = (H + block_size - 1) // block_size
    cols = (W + block_size - 1) // block_size

    # Store threshold(s) for each block
    threshold_map = np.empty((rows, cols), dtype=object)

    # Store whether each block uses the global threshold
    global_mask = np.zeros((rows, cols), dtype=bool)

    for r in range(0, H, block_size):

        for c in range(0, W, block_size):

            block = gray[
                r:r + block_size,
                c:c + block_size
            ]

            use_global = block.std() < min_std

            if use_global:
                th = global_th
            else:
                th = _thresholds(
                    compute_histogram(block), method
                )

            # Convert pixel coordinates to block indices
            br = r // block_size
            bc = c // block_size

            # Store actual threshold values
            if method == "spectral":
                threshold_map[br, bc] = tuple(th)
            else:
                threshold_map[br, bc] = (int(th),)

            global_mask[br, bc] = use_global

            # Apply threshold
            out[r:r + block_size, c:c + block_size] = \
                _apply_thresholds(block, th, method)

    if return_details:
        return out, threshold_map, global_mask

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
