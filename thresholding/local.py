# Owner: B — thresholding/local.py
# Local (block-wise) thresholding: a global method run on each block
from __future__ import annotations

import numpy as np

from image_io import binarize, compute_histogram
from thresholding.optimal import optimal_from_histogram
from thresholding.otsu import otsu_from_histogram
from thresholding.spectral import apply_classes, spectral_thresholds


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
    raise NotImplementedError("TODO (B): local_threshold")


if __name__ == "__main__":
    import time

    from image_io import load_test_image, save_output, to_gray

    gray = to_gray(load_test_image("mri"))
    for method in ("otsu", "optimal", "spectral"):
        t0 = time.perf_counter()
        out = local_threshold(gray, block_size=64, method=method)
        dt = time.perf_counter() - t0
        print(f"MRI {gray.shape}, local {method}: {dt:.4f} s, values = {np.unique(out).tolist()}")
        print("saved", save_output(f"local_{method}.png", out))
