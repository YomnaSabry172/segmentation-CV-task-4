# Owner: Lead — segmentation/kmeans.py
# K-means clustering (k-means++ init) on pixel features
from __future__ import annotations

import numpy as np

from image_io import pixel_features, squared_distances


def _kmeanspp_init(X: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    """Pick k starting centers that are spread out (k-means++).

    1st center = a random point. Every next center = a random point picked with probability
    proportional to D = squared distance to its NEAREST chosen center, so far points are more likely.

    Args:
        X: (N, d) points.
        k: number of centers.
        rng: random generator (seeded by the caller, so results are repeatable).
    Returns:
        (k, d) float64 starting centers.
    """
    N = len(X)
    centers = np.empty((k, X.shape[1]))
    centers[0] = X[rng.integers(N)]                          # 1st center: any random point

    # D[i] = squared distance from point i to its nearest center so far
    D = squared_distances(X, centers[:1]).ravel()
    for j in range(1, k):
        if D.sum() == 0:
            # every point already sits exactly on a center: the image has fewer distinct
            # colors than k, and D / D.sum() would be 0 / 0, so just pick any point
            centers[j] = X[rng.integers(N)]
        else:
            centers[j] = X[rng.choice(N, p=D / D.sum())]     # far points are more likely
        # adding a center can only make a point's nearest distance smaller, and only because
        # of the NEW center: update D with it alone instead of recomputing all centers
        D = np.minimum(D, squared_distances(X, centers[j:j + 1]).ravel())
    return centers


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
    rng = np.random.default_rng(seed)
    X = features
    N, d = X.shape
    C = _kmeanspp_init(X, k, rng)

    for it in range(1, max_iter + 1):
        # (N, k) table: row = point, column = center. Computed ONCE per iteration.
        dist = squared_distances(X, C)

        # ASSIGN: every point goes to its nearest center (all points at once, no loop)
        labels = dist.argmin(axis=1)

        # UPDATE: each center moves to the mean of its points.
        # bincount(labels, weights=x) adds up x per cluster in one pass over the points.
        counts = np.bincount(labels, minlength=k)
        sums = np.stack([np.bincount(labels, weights=X[:, ch], minlength=k) for ch in range(d)], axis=1)
        new_C = C.copy()
        filled = counts > 0
        new_C[filled] = sums[filled] / counts[filled, None]

        # EMPTY CLUSTER: a center that got no points moves to the point worst served by its
        # own center. Reuses the same table: dist[i, labels[i]] = point i's distance to its center.
        own = dist[np.arange(N), labels]
        for j in np.flatnonzero(~filled):
            far = own.argmax()
            new_C[j] = X[far]
            own[far] = -1                                    # the next empty cluster takes another point

        # STOP when no center moved more than tol (or the iteration limit is reached)
        shift = np.sqrt(((new_C - C) ** 2).sum(axis=1)).max()
        if shift < tol or it == max_iter:
            break                                            # C = exactly the centers that produced `labels`
        C = new_C
    return labels, C, it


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
    H, W = img.shape[:2]
    X = pixel_features(img, use_xy, xy_weight)              # image → (H*W, d) points
    labels, _, _ = kmeans(X, k, max_iter=max_iter)          # k-means only sees points
    return labels.reshape(H, W).astype(np.int32)            # points → image shape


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
