# Owner: Lead — segmentation/region_growing.py
# Seeded region growing (BFS, running region mean)
from __future__ import annotations

from collections import deque

import numpy as np


def region_grow(img: np.ndarray, seeds: list[tuple[int, int]], threshold: float = 15.0,
                connectivity: int = 8) -> np.ndarray:
    """Grow one region from each seed.

    BFS from each seed (row, col). A neighbor joins if distance(pixel, CURRENT region mean)
    <= threshold (gray |a − b|, color Euclidean). Taken pixels are never re-assigned. A seed inside
    an earlier region is skipped (its label stays unused).

    Args:
        img: (H, W) gray or (H, W, 3) RGB, uint8.
        seeds: list of (row, col).
        threshold: max distance to the region mean.
        connectivity: 8 or 4 neighbors.
    Returns:
        (H, W) int32: 0 = unassigned, i = grown from seed i (1-based).
    """
    raise NotImplementedError("TODO (Lead): region_grow")


if __name__ == "__main__":
    import time

    from image_io import is_gray, labels_to_mean_color, load_test_image, save_output, to_gray

    img = load_test_image("face")
    img = to_gray(img) if is_gray(img) else img
    H, W = img.shape[:2]
    seeds = [(H // 2, W // 2)]                       # no clicks outside the UI: use the center
    t0 = time.perf_counter()
    labels = region_grow(img, seeds, threshold=15.0)
    dt = time.perf_counter() - t0
    print(f"face {img.shape}, seed {seeds[0]}: {dt:.3f} s, grown = {(labels > 0).mean():.1%} of the image")
    print("saved", save_output("region_growing.png", labels_to_mean_color(img, labels, unassigned_label=0)))
