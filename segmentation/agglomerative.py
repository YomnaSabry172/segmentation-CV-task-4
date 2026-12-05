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
    H, W = img.shape[:2]
    if img.ndim == 2:                                       # GRAY: key = gray level
        keys = img.ravel().astype(np.int64)
        values = keys[:, None].astype(np.float64)           # (N, 1)
    else:                                                   # COLOR: key = 3D bin index
        b = bins_per_channel
        q = (img.astype(np.int64) * b) // 256               # each channel -> 0..b-1
        keys = (q[..., 0] * b * b + q[..., 1] * b + q[..., 2]).ravel()
        values = img.reshape(-1, 3).astype(np.float64)      # (N, 3)
    _, pixel_cluster, counts = np.unique(keys, return_inverse=True, return_counts=True)
    pixel_cluster = pixel_cluster.ravel()
    m, d = len(counts), values.shape[1]
    reps = np.zeros((m, d))
    for ch in range(d):                                     # mean value per initial cluster
        reps[:, ch] = np.bincount(pixel_cluster, weights=values[:, ch], minlength=m) / counts
    return reps, counts.astype(np.float64), pixel_cluster.reshape(H, W).astype(np.int32)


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
    m = len(reps)
    n = counts.astype(np.float64).copy()
    D = squared_distances(reps, reps).astype(np.float64)
    np.fill_diagonal(D, np.inf)
    owner = np.arange(m)                       # which surviving cluster each rep belongs to
    n_active = m
    while n_active > n_clusters:
        i, j = np.unravel_index(np.argmin(D), D.shape)
        if i > j:
            i, j = j, i                        # smaller index survives
        d_ij = D[i, j]                         # save BEFORE overwriting
        d_i, d_j = D[i].copy(), D[j].copy()
        # Lance-Williams: new distance to every other cluster from the OLD distances
        if linkage == "single":
            new_row = np.minimum(d_i, d_j)
        elif linkage == "complete":
            new_row = np.maximum(d_i, d_j)
        elif linkage == "average":
            new_row = (n[i] * d_i + n[j] * d_j) / (n[i] + n[j])
        elif linkage == "centroid":
            new_row = ((n[i] * d_i + n[j] * d_j) / (n[i] + n[j])
                       - n[i] * n[j] * d_ij / (n[i] + n[j]) ** 2)
        else:
            raise ValueError(f"unknown linkage {linkage}")
        D[i, :] = new_row
        D[:, i] = new_row
        D[i, i] = np.inf
        D[j, :] = np.inf                       # j is gone (after building the new row)
        D[:, j] = np.inf
        owner[owner == j] = i
        n[i] += n[j]
        n_active -= 1
    _, final = np.unique(owner, return_inverse=True)   # relabel survivors 0..n_clusters-1
    return final.ravel()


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
    reps, counts, pixel_cluster = initial_clusters(img, bins_per_channel)
    n_clusters = min(n_clusters, len(reps))
    final = agglomerate(reps, counts, n_clusters, linkage)
    return final[pixel_cluster].astype(np.int32)       # pixel -> initial cluster -> final cluster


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