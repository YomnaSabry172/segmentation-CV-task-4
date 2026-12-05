# Owner: D — segmentation/agglomerative.py
# Agglomerative (bottom-up) clustering starting from gray levels / color bins
from __future__ import annotations

import numpy as np

from image_io import squared_distances


def initial_clusters(img: np.ndarray, bins_per_channel: int = 8) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Starting clusters (instead of single pixels, which would need an N × N matrix).

    Gray: one cluster per gray level present. Color: one cluster per non-empty color bin.

    Args:
        img: (H, W) gray or (H, W, 3) RGB, uint8.
        bins_per_channel: color only: bins per channel (8 → up to 512 clusters).
    Returns:
        (reps (m, d) mean value per cluster, counts (m,), pixel_cluster (H, W) int32).
    """
    raise NotImplementedError("TODO (D): initial_clusters")


def agglomerate(reps: np.ndarray, counts: np.ndarray, n_clusters: int, linkage: str = "centroid") -> np.ndarray:
    """Merge the 2 closest clusters until n_clusters remain.

    Distances are updated with Lance–Williams (single | complete | average | centroid) on squared
    Euclidean distances.

    Args:
        reps: (m, d) cluster representatives (mean values).
        counts: (m,) pixels per cluster (weights).
        n_clusters: how many clusters to keep.
        linkage: "single", "complete", "average" or "centroid".
    Returns:
        (m,) final label per rep, values 0..n_clusters−1.
    """
    raise NotImplementedError("TODO (D): agglomerate")


def agglomerative_segment(img: np.ndarray, n_clusters: int = 4, linkage: str = "centroid",
                          bins_per_channel: int = 8) -> np.ndarray:
    """Segment an image: initial_clusters → agglomerate → map back to pixels.

    Args:
        img: (H, W) gray or (H, W, 3) RGB, uint8.
        n_clusters: number of regions.
        linkage: "single", "complete", "average" or "centroid".
        bins_per_channel: color only: bins per channel for the starting clusters.
    Returns:
        (H, W) int32 labels 0..n_clusters−1.
    """
    raise NotImplementedError("TODO (D): agglomerative_segment")


if __name__ == "__main__":
    import time

    from image_io import is_gray, labels_to_mean_color, load_test_image, save_output, to_gray

    img = load_test_image("face")
    img = to_gray(img) if is_gray(img) else img
    for linkage in ("single", "complete", "average", "centroid"):
        t0 = time.perf_counter()
        labels = agglomerative_segment(img, n_clusters=4, linkage=linkage)
        dt = time.perf_counter() - t0
        print(f"face {img.shape}, {linkage}: {dt:.3f} s, regions = {len(np.unique(labels))}")
        print("saved", save_output(f"agglomerative_{linkage}.png", labels_to_mean_color(img, labels)))
