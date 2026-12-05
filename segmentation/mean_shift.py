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
    raise NotImplementedError("TODO (D): mean_shift")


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
    raise NotImplementedError("TODO (D): mean_shift_segment")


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
