# Owner: Lead — segmentation/region_growing.py
# Seeded region growing (BFS, running region mean)
from __future__ import annotations

from collections import deque

import numpy as np

# neighbor offsets (row change, col change): looping over them = "look at the neighbors"
_OFFSETS_8 = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
_OFFSETS_4 = [(-1, 0), (1, 0), (0, -1), (0, 1)]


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
    H, W = img.shape[:2]
    # (H, W, channels) as plain Python lists: gray (1 value) and color (3 values) use the SAME
    # code, and Python lists are faster than NumPy when we read one pixel at a time
    pix = img.reshape(H, W, -1).astype(np.float64).tolist()
    labels = np.zeros((H, W), dtype=np.int32)          # 0 = unassigned, also means "not visited"
    thr2 = threshold ** 2                              # compare squared distances: no sqrt per check
    offsets = _OFFSETS_8 if connectivity == 8 else _OFFSETS_4

    for label, (r0, c0) in enumerate(seeds, start=1):
        if labels[r0, c0] != 0:
            continue                                   # seed is inside an earlier region
        labels[r0, c0] = label
        region_sum = list(pix[r0][c0])                 # running sum of the region's pixels
        count = 1
        mean = list(region_sum)                        # region mean: updated ONLY when a pixel joins
        queue = deque([(r0, c0)])                      # pixels whose neighbors still need checking

        while queue:                                   # BFS: the region grows outward in rings
            r, c = queue.popleft()
            for dr, dc in offsets:
                nr, nc = r + dr, c + dc
                if not (0 <= nr < H and 0 <= nc < W) or labels[nr, nc] != 0:
                    continue                           # outside the image or already taken
                v = pix[nr][nc]
                dist2 = sum((a - m) ** 2 for a, m in zip(v, mean))   # (a−b)² gray, squared Euclidean color
                if dist2 <= thr2:                      # same test as distance <= threshold
                    labels[nr, nc] = label
                    count += 1
                    for ch in range(len(v)):
                        region_sum[ch] += v[ch]
                    mean = [s / count for s in region_sum]           # region changed → new mean
                    queue.append((nr, nc))
    return labels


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
