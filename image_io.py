# Owner: Lead — image_io.py
# Shared helpers: image loading, gray conversion, histogram, binarize, pixel features, distances, display
from __future__ import annotations

from pathlib import Path

import cv2  # file I/O only: imdecode / imencode
import numpy as np

REPO_DIR = Path(__file__).resolve().parent
IMAGES_DIR = REPO_DIR / "images"
OUTPUTS_DIR = REPO_DIR / "outputs"


# ----------------------------------------------------------------------------- loading / saving

def load_rgb(path: str) -> np.ndarray:
    """Read an image file as RGB.

    np.fromfile + cv2.imdecode instead of cv2.imread: imread silently returns None on Windows
    when the path has non-English characters (e.g. an Arabic folder name).

    Args:
        path: image file path.
    Returns:
        (H, W, 3) uint8 RGB. Gray files are stacked to 3 equal channels.
    Raises:
        ValueError: the file is missing or is not a readable image.
    """
    try:
        data = np.fromfile(path, dtype=np.uint8)
    except OSError as e:
        raise ValueError(f"Cannot open file: {path}") from e
    bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)   # always 3 channels (gray → 3 equal channels)
    if bgr is None:
        raise ValueError(f"Not a readable image: {path}")
    return np.ascontiguousarray(bgr[..., ::-1])  # BGR → RGB


def load_test_image(keyword: str) -> np.ndarray:
    """First image in images/ whose file name contains `keyword` (case-insensitive). Self-tests only.

    Args:
        keyword: e.g. "mri", "ct", "face", "sphinx".
    Returns:
        (H, W, 3) uint8 RGB.
    Raises:
        FileNotFoundError: no matching image in images/.
    """
    for p in sorted(IMAGES_DIR.iterdir()) if IMAGES_DIR.is_dir() else []:
        if keyword.lower() in p.name.lower() and p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}:
            return load_rgb(str(p))
    raise FileNotFoundError(f"No image with '{keyword}' in its name in {IMAGES_DIR}")


def save_output(name: str, img: np.ndarray) -> Path:
    """Save a uint8 gray (H, W) or RGB (H, W, 3) image to outputs/<name>. Self-tests only.

    Args:
        name: file name, e.g. "otsu.png".
        img: uint8 image.
    Returns:
        The path written. The outputs/ folder is created if needed.
    """
    OUTPUTS_DIR.mkdir(exist_ok=True)
    path = OUTPUTS_DIR / name
    out = img if img.ndim == 2 else img[..., ::-1]           # RGB → BGR for OpenCV
    ok, buf = cv2.imencode(path.suffix or ".png", out)
    if not ok:
        raise ValueError(f"Cannot encode image as {path.suffix}")
    buf.tofile(str(path))                                    # non-English-path safe
    return path


# ----------------------------------------------------------------------------- gray / histogram / binary

def to_gray(rgb: np.ndarray) -> np.ndarray:
    """Luminance 0.299R + 0.587G + 0.114B, rounded.

    Args:
        rgb: (H, W, 3) uint8, or (H, W) which is returned as is.
    Returns:
        (H, W) uint8.
    """
    if rgb.ndim == 2:
        return rgb
    f = rgb.astype(np.float64)
    gray = 0.299 * f[..., 0] + 0.587 * f[..., 1] + 0.114 * f[..., 2]
    return np.round(gray).astype(np.uint8)                   # max is exactly 255, no clipping needed


def is_gray(rgb: np.ndarray) -> bool:
    """True if the image has no color: 2D, or all 3 channels equal.

    Args:
        rgb: (H, W) or (H, W, 3) image.
    Returns:
        bool.
    """
    if rgb.ndim == 2:
        return True
    return bool(np.array_equal(rgb[..., 0], rgb[..., 1]) and np.array_equal(rgb[..., 1], rgb[..., 2]))


def compute_histogram(gray: np.ndarray) -> np.ndarray:
    """Number of pixels per gray level.

    Args:
        gray: (H, W) uint8.
    Returns:
        (256,) int64.
    """
    return np.bincount(gray.ravel(), minlength=256).astype(np.int64)


def binarize(gray: np.ndarray, T: float) -> np.ndarray:
    """The team-wide threshold rule (the ONLY place it lives): <= T → 0, > T → 255.

    Args:
        gray: (H, W) uint8.
        T: threshold.
    Returns:
        (H, W) uint8 with values 0 / 255.
    """
    return np.where(gray > T, 255, 0).astype(np.uint8)


# ----------------------------------------------------------------------------- features / distances

def pixel_features(img: np.ndarray, use_xy: bool = False, xy_weight: float = 1.0) -> np.ndarray:
    """One row per pixel (row-major), used by k-means and mean shift.

    Args:
        img: (H, W) gray or (H, W, 3) RGB, uint8.
        use_xy: append the pixel position.
        xy_weight: multiplies x and y (how much position matters).
    Returns:
        (H*W, d) float64. Gray → [I] (d=1), color → [R, G, B] (d=3), + [x, y] if use_xy.
        x = c*255/max(W-1, 1)*xy_weight, y = r*255/max(H-1, 1)*xy_weight: same 0..255 scale as colors.
    """
    H, W = img.shape[:2]
    X = img.reshape(H * W, -1).astype(np.float64)
    if not use_xy:
        return X
    rows, cols = np.mgrid[0:H, 0:W]
    x = cols.ravel() * (255.0 / max(W - 1, 1)) * xy_weight   # max(..., 1): 1-pixel-wide image
    y = rows.ravel() * (255.0 / max(H - 1, 1)) * xy_weight
    return np.column_stack([X, x, y])


def squared_distances(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Squared Euclidean distance between every row of A and every row of B.

    Uses |a − b|² = |a|² − 2·a·b + |b|²: only an (n, m) array is built (no (n, m, d) temporary),
    so it is faster and uses much less memory than broadcasting A[:, None] − B[None].

    Args:
        A: (n, d) float64.
        B: (m, d) float64.
    Returns:
        (n, m) float64, >= 0.
    """
    A = np.asarray(A, dtype=np.float64)
    B = np.asarray(B, dtype=np.float64)
    a2 = (A * A).sum(axis=1)                                 # |a|², once per row
    b2 = (B * B).sum(axis=1)                                 # |b|², once per row
    n, m = len(A), len(B)
    chunk = n if n * m <= 5e7 else max(1, int(5e7 // max(m, 1)))   # rows per chunk (≈ 400 MB max)
    out = np.empty((n, m))
    for s in range(0, n, chunk):
        e = s + chunk
        out[s:e] = a2[s:e, None] - 2.0 * (A[s:e] @ B.T) + b2[None, :]
    return np.maximum(out, 0.0, out=out)                     # tiny negative rounding errors → 0


# ----------------------------------------------------------------------------- display helpers

def labels_to_mean_color(img: np.ndarray, labels: np.ndarray, unassigned_label: int | None = None) -> np.ndarray:
    """Paint every region with its mean color (or mean gray).

    Args:
        img: (H, W) gray or (H, W, 3) RGB, uint8.
        labels: (H, W) int label map. Unused label values (gaps) are fine.
        unassigned_label: pixels with this label keep a FADED copy of the original
            (region growing uses 0), so "not reached" never looks like a dark region.
    Returns:
        uint8 image, same shape as img.
    """
    H, W = labels.shape
    flat = labels.ravel().astype(np.int64)
    values = img.reshape(H * W, -1).astype(np.float64)
    K = int(flat.max()) + 1
    counts = np.bincount(flat, minlength=K)
    # mean per label: sum of each channel per label / count (one pass per channel)
    means = np.stack([np.bincount(flat, weights=values[:, ch], minlength=K) for ch in range(values.shape[1])], axis=1)
    means /= np.maximum(counts, 1)[:, None]                  # unused labels: avoid 0/0
    out = means[flat]                                        # every pixel → its region's mean
    if unassigned_label is not None:
        # not reached: 35% original + 65% white = a pale copy. Regions are flat colors,
        # the pale copy still shows the original texture, so the two can't be confused
        free = flat == unassigned_label
        out[free] = 0.35 * values[free] + 0.65 * 255.0
    return np.round(out).astype(np.uint8).reshape(img.shape)


def to_qpixmap(img: np.ndarray):
    """Convert a uint8 numpy image to a QPixmap for display.

    PyQt5 is imported here, not at the top, so method self-tests never need Qt.

    Args:
        img: (H, W) gray or (H, W, 3) RGB, uint8.
    Returns:
        QPixmap (owns its own copy of the pixels).
    """
    from PyQt5.QtGui import QImage, QPixmap

    a = np.ascontiguousarray(img)
    h, w = a.shape[:2]
    if a.ndim == 2:
        qimg = QImage(a.data, w, h, a.strides[0], QImage.Format_Grayscale8)
    else:
        qimg = QImage(a.data, w, h, a.strides[0], QImage.Format_RGB888)
    return QPixmap.fromImage(qimg.copy())                    # copy: don't point into numpy memory
