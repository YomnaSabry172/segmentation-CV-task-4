# Owner: D — segmentation/mean_shift.py
# Mean shift clustering (flat kernel) on a pixel sample
from __future__ import annotations

import numpy as np

from image_io import pixel_features, squared_distances


def mean_shift(points: np.ndarray, max_iter: int = 50, tol: float = 1e-3) -> tuple[np.ndarray, np.ndarray]:
    """Mean shift with a flat kernel of radius 1.

    Points are ALREADY scaled so bandwidth = 1. Shift windows to the mean of the points within
    radius 1; a window that moved < tol is finished and not moved again. Merge converged windows
    closer than 0.5.

    Args:
        points: (n, d) float64, scaled by the bandwidths.
        max_iter: safety limit on iterations.
        tol: a window that moves less than this has converged.
    Returns:
        (labels (n,), modes (m, d)).
    """
    X = points                                    # the data (never moves)
    pos = points.copy()                           # the windows (they move)
    active = np.ones(len(pos), dtype=bool)        # windows that are still moving
    for _ in range(max_iter):
        idx = np.flatnonzero(active)
        if idx.size == 0:
            break                                 # every window has converged
        # flat kernel as a matrix: 1 = data point inside the window (radius 1)
        W = (squared_distances(pos[idx], X) < 1.0).astype(np.float64)
        new = (W @ X) / W.sum(axis=1, keepdims=True)              # mean of points in each window
        moved = np.sqrt(((new - pos[idx]) ** 2).sum(axis=1))      # how far each window moved
        pos[idx] = new
        active[idx[moved < tol]] = False          # barely moved -> at its peak -> done

    # merge windows that reached the same peak (closer than 0.5)
    modes: list[np.ndarray] = []
    labels = np.empty(len(pos), dtype=np.int64)
    for i, p in enumerate(pos):
        for m_idx, m in enumerate(modes):
            if np.sum((p - m) ** 2) < 0.25:       # distance < 0.5 (squared: 0.25)
                labels[i] = m_idx
                break
        else:                                     # no close mode -> new mode
            modes.append(p)
            labels[i] = len(modes) - 1
    return labels, np.array(modes)


def mean_shift_segment(img: np.ndarray, bandwidth_color: float = 20.0, use_xy: bool = False,
                       bandwidth_spatial: float = 40.0, sample_size: int = 2000,
                       seed: int | None = 0) -> np.ndarray:
    """Segment an image with mean shift.

    features / bandwidths → mean_shift on a random sample → every pixel gets its nearest mode.

    Args:
        img: (H, W) gray or (H, W, 3) RGB, uint8.
        bandwidth_color: window radius for the color part.
        use_xy: add pixel position to the features.
        bandwidth_spatial: window radius for the position part, on the 0..255 position scale of
            pixel_features (not pixels).
        sample_size: number of pixels mean shift runs on.
        seed: random seed for the sample.
    Returns:
        (H, W) int32 labels.
    """
    H, W = img.shape[:2]
    c = 1 if img.ndim == 2 else 3                 # number of value channels
    X = pixel_features(img, use_xy, 1.0)          # (H*W, c) or (H*W, c+2)
    X[:, :c] /= bandwidth_color                   # after scaling, the window radius is 1
    if use_xy:
        X[:, c:] /= bandwidth_spatial
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(X), min(sample_size, len(X)), replace=False)
    _, modes = mean_shift(X[idx])                 # mean shift on the sample only
    labels = squared_distances(X, modes).argmin(axis=1)   # every pixel -> nearest mode
    return labels.reshape(H, W).astype(np.int32)


if __name__ == "__main__":
    import time

    from image_io import is_gray, labels_to_mean_color, load_test_image, save_output, to_gray

    img = load_test_image("face")
    img = to_gray(img) if is_gray(img) else img
    t0 = time.perf_counter()
    labels = mean_shift_segment(img, bandwidth_color=20.0)
    dt = time.perf_counter() - t0
    print(f"face {img.shape}, color bw=20: {dt:.3f} s, regions = {len(np.unique(labels))}, "
          f"labels {labels.shape} {labels.dtype}")
    print("saved", save_output("mean_shift.png", labels_to_mean_color(img, labels)))