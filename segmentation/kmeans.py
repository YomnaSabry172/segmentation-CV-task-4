# Owner: Lead — segmentation/kmeans.py
# K-means clustering (k-means++ init) on pixel features
from __future__ import annotations

import numpy as np

from image_io import pixel_features, squared_distances


def kmeans(features: np.ndarray, k: int, max_iter: int = 100, tol: float = 1e-3,
           seed: int | None = 0) -> tuple[np.ndarray, np.ndarray, int]:
    """K-means on points: k-means++ init, then assign / update until centers move < tol.

    Distances are computed once per iteration and reused (assign + empty-cluster fix).

    Args:
        features: (N, d) float64 points.
        k: number of clusters.
        max_iter: safety limit on iterations.
        tol: stop when the biggest center move is below this.
        seed: random seed (same seed → same result).
    Returns:
        (labels (N,), centers (k, d) that produced those labels, n_iter).
    """
    raise NotImplementedError("TODO (Lead): kmeans")


def kmeans_segment(img: np.ndarray, k: int, use_xy: bool = False, xy_weight: float = 0.5,
                   max_iter: int = 100) -> np.ndarray:
    """Segment an image with k-means: pixel_features → kmeans → label map.

    Args:
        img: (H, W) gray or (H, W, 3) RGB, uint8.
        k: number of regions.
        use_xy: add pixel position to the features.
        xy_weight: how much position matters.
        max_iter: safety limit on iterations.
    Returns:
        (H, W) int32 labels 0..k−1.
    """
    raise NotImplementedError("TODO (Lead): kmeans_segment")


if __name__ == "__main__":
    import time

    from image_io import is_gray, labels_to_mean_color, load_test_image, save_output, to_gray

    img = load_test_image("face")
    img = to_gray(img) if is_gray(img) else img
    t0 = time.perf_counter()
    labels = kmeans_segment(img, k=4)
    dt = time.perf_counter() - t0
    print(f"face {img.shape}, k=4: {dt:.3f} s, regions = {len(np.unique(labels))}, "
          f"labels {labels.shape} {labels.dtype}")
    print("saved", save_output("kmeans.png", labels_to_mean_color(img, labels)))
