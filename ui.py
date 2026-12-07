# Owner: Lead — ui.py
# PyQt5 main window: Thresholding tab + Segmentation tab, status bar with timing
from __future__ import annotations

import time
import traceback
from pathlib import Path

import numpy as np
from PyQt5.QtCore import QPointF, Qt, pyqtSignal
from PyQt5.QtGui import QColor, QFont, QPainter, QPalette, QPen
from PyQt5.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout, QFrame,
    QGridLayout, QHBoxLayout, QLabel, QMainWindow, QMessageBox, QPushButton, QSizePolicy,
    QSpinBox, QStackedWidget, QTabWidget, QVBoxLayout, QWidget,
)
# matplotlib's Qt canvas (PyQt5 is already imported, so it uses PyQt5)
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure

import image_io
from segmentation.agglomerative import agglomerative_segment
from segmentation.kmeans import kmeans_segment
from segmentation.mean_shift import mean_shift_segment
from segmentation.region_growing import region_grow
from thresholding.local import local_threshold
from thresholding.optimal import optimal_threshold
from thresholding.otsu import otsu_threshold
from thresholding.spectral import spectral_threshold

from PyQt5.QtWidgets import (
    QTableWidget,
    QTableWidgetItem,
    QAbstractItemView,
    QHeaderView
)

# ----------------------------------------------------------------------------- theme

BG = "#F7FBFB"        # window background, image area
PANEL = "#D6F0EE"     # controls panel, inactive tabs
PRIMARY = "#2A9D8F"   # buttons, active tab, histogram bars
ACCENT = "#E76F51"    # threshold lines, seed dots
DARK = "#264653"      # text, status bar, hover

IMAGE_FILTER = "Images (*.png *.jpg *.jpeg *.bmp *.tif *.tiff)"

STYLESHEET = f"""
QFrame#controls {{ background: {PANEL}; border-radius: 10px; }}
QFrame#imageBox {{ background: white; border: 1px solid {PANEL}; border-radius: 10px; }}
QLabel {{ color: {DARK}; background: transparent; }}
QLabel#section {{ font-weight: bold; margin-top: 6px; }}
QLabel#boxTitle {{ font-weight: bold; font-size: 11pt; }}
QLabel#note {{ font-style: italic; font-size: 9pt; }}
QPushButton {{
    background: {PRIMARY}; color: white; font-weight: bold; font-size: 11pt;
    border: none; border-radius: 6px; padding: 8px 12px;
}}
QPushButton:hover {{ background: {DARK}; }}
QPushButton:pressed {{ background: #1B323B; }}
QPushButton#secondary {{
    background: white; color: {DARK}; font-weight: normal; font-size: 10pt;
    border: 1px solid {PRIMARY}; padding: 5px 10px;
}}
QPushButton#secondary:hover {{ background: {PANEL}; }}
QComboBox, QSpinBox, QDoubleSpinBox {{
    background: white; color: {DARK}; border: 1px solid #9CCFCA; border-radius: 4px; padding: 3px 6px;
}}
QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus {{ border: 1px solid {PRIMARY}; }}
QComboBox QAbstractItemView {{ background: white; color: {DARK}; selection-background-color: {PRIMARY}; }}
QCheckBox {{ color: {DARK}; background: transparent; }}
QTabWidget::pane {{ border: none; }}
QTabBar::tab {{
    background: {PANEL}; color: {DARK}; padding: 8px 22px; margin-right: 3px;
    border-top-left-radius: 6px; border-top-right-radius: 6px;
}}
QTabBar::tab:selected {{ background: {PRIMARY}; color: white; }}
QStatusBar {{ background: {DARK}; color: {BG}; }}
"""


def apply_theme(app: QApplication) -> None:
    """Apply the palette + stylesheet to the whole app.

    Args:
        app: the QApplication.
    """
    pal = app.palette()
    pal.setColor(QPalette.Window, QColor(BG))
    pal.setColor(QPalette.WindowText, QColor(DARK))
    pal.setColor(QPalette.Base, QColor("white"))
    pal.setColor(QPalette.Text, QColor(DARK))
    pal.setColor(QPalette.Highlight, QColor(PRIMARY))
    pal.setColor(QPalette.HighlightedText, QColor("white"))
    app.setPalette(pal)
    app.setFont(QFont("Segoe UI", 10))   # Windows UI font; Qt falls back to the system font elsewhere
    app.setStyleSheet(STYLESHEET)


# ----------------------------------------------------------------------------- coordinate mapping

def widget_to_image_coords(x: float, y: float, lw: int, lh: int, iw: int, ih: int) -> tuple[int, int] | None:
    """Map a click inside the label to an image pixel.

    The pixmap is scaled with KeepAspectRatio and centered in the label, so:
    scale = min(lw/iw, lh/ih), ox = (lw − iw*scale)/2, oy = (lh − ih*scale)/2.

    Args:
        x, y: click position inside the label's contents area.
        lw, lh: label contents width / height.
        iw, ih: image width / height.
    Returns:
        (row, col), or None if the click is outside the image.
    """
    scale = min(lw / iw, lh / ih)
    ox = (lw - iw * scale) / 2
    oy = (lh - ih * scale) / 2
    col = int((x - ox) / scale)
    row = int((y - oy) / scale)
    if 0 <= row < ih and 0 <= col < iw and x >= ox and y >= oy:
        return row, col
    return None


# ----------------------------------------------------------------------------- widgets

class ClickableLabel(QLabel):
    """Shows a numpy image scaled to fit (KeepAspectRatio, centered), with optional seed dots.

    Emits clicked(x, y) in widget coordinates on a left click.
    """

    clicked = pyqtSignal(int, int)

    def __init__(self, placeholder: str):
        super().__init__(placeholder)
        self.setAlignment(Qt.AlignCenter)
        self.setMinimumSize(220, 180)
        # Ignored: the label never grows to the pixmap size (no resize feedback loop)
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        self._pixmap = None          # full-resolution pixmap, built ONCE per image
        self._img_size = None        # (width, height) of the image
        self._points = []            # seed dots as (row, col)

    def set_image(self, img: np.ndarray) -> None:
        """Show a new image (uint8 gray or RGB) and remove the dots."""
        self._pixmap = image_io.to_qpixmap(img)
        self._img_size = (img.shape[1], img.shape[0])
        self._points = []
        self._refresh()

    def clear_image(self, placeholder: str) -> None:
        """Remove the image and show a text instead."""
        self._pixmap = None
        self._img_size = None
        self._points = []
        self.clear()
        self.setText(placeholder)

    def set_points(self, points: list[tuple[int, int]]) -> None:
        """Draw these (row, col) points as seed dots."""
        self._points = list(points)
        self._refresh()

    def image_size(self) -> tuple[int, int] | None:
        """(width, height) of the shown image, or None."""
        return self._img_size

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._refresh()

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.clicked.emit(event.x(), event.y())

    def _refresh(self) -> None:
        """Rescale the cached pixmap to the label size and draw the seed dots on top."""
        if self._pixmap is None:
            return
        r = self.contentsRect()
        scaled = self._pixmap.scaled(r.width(), r.height(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
        if self._points:
            s = scaled.width() / self._img_size[0]            # display pixels per image pixel
            p = QPainter(scaled)
            p.setRenderHint(QPainter.Antialiasing)
            p.setPen(QPen(QColor("white"), 1.5))              # white outline: visible on any image
            p.setBrush(QColor(ACCENT))
            for row, col in self._points:
                p.drawEllipse(QPointF((col + 0.5) * s, (row + 0.5) * s), 5, 5)
            p.end()
        self.setPixmap(scaled)


class HistogramCanvas(FigureCanvasQTAgg):
    """Matplotlib histogram. Bars are drawn once per image; Run only replaces the threshold lines."""

    def __init__(self):
        fig = Figure(figsize=(6, 2.2), facecolor=BG, tight_layout=True)
        super().__init__(fig)
        self.ax = fig.add_subplot(111)
        self._lines = []                                       # threshold lines + their labels
        self._style_axes()
        self.ax.text(0.5, 0.5, "Load an image to see its histogram", ha="center", va="center",
                     color=DARK, transform=self.ax.transAxes)

    def _style_axes(self) -> None:
        ax = self.ax
        ax.set_facecolor("white")
        ax.tick_params(colors=DARK, labelsize=8)
        for spine in ax.spines.values():
            spine.set_color("#9CCFCA")
        ax.set_xlim(-0.5, 255.5)
        ax.set_xlabel("gray level", color=DARK, fontsize=8)
        ax.set_ylabel("pixels", color=DARK, fontsize=8)

    def set_histogram(self, hist: np.ndarray) -> None:
        """Draw the bars of a (256,) histogram (once per loaded image)."""
        self.ax.clear()
        self._lines = []
        self._style_axes()
        # stairs = 256 bars as ONE shape (much faster than 256 separate bars)
        self.ax.stairs(hist, np.arange(257) - 0.5, fill=True, color=PRIMARY)
        self.draw_idle()

    def set_thresholds(self, thresholds: list[int]) -> None:
        """Replace the threshold lines (the bars are not redrawn)."""
        for artist in self._lines:
            artist.remove()
        self._lines = []
        top = self.ax.get_ylim()[1]
        for t in thresholds:
            self._lines.append(self.ax.axvline(t, color=ACCENT, linewidth=2))
            self._lines.append(self.ax.text(t + 2, top * 0.92, f"T={t}", color=ACCENT,
                                            fontsize=8, fontweight="bold"))
        self.draw_idle()


# ----------------------------------------------------------------------------- main window

class MainWindow(QMainWindow):
    """Main window: Thresholding tab, Segmentation tab, status bar."""

    def __init__(self):
        super().__init__()
        self.setWindowTitle("Task 4 — Thresholding & Segmentation")
        self.resize(1300, 820)

        # cached data: computed ONCE on load, reused by every Run (CLAUDE.md §8)
        self.t_gray = None      # thresholding tab: gray image
        self.t_hist = None      # thresholding tab: its histogram
        self.s_img = None       # segmentation tab: 2D if gray, RGB if color
        self.seeds = []         # region growing seeds (row, col)

        tabs = QTabWidget()
        bold = tabs.font()
        bold.setBold(True)
        tabs.tabBar().setFont(bold)   # bold set in code (not the stylesheet) so Qt sizes the tabs for it
        tabs.addTab(self._build_threshold_tab(), "Thresholding")
        tabs.addTab(self._build_segment_tab(), "Segmentation")
        self.setCentralWidget(tabs)
        self.statusBar().showMessage("Load an image to start.")

    # ------------------------------------------------------------------ small builders

    @staticmethod
    def _controls_frame() -> tuple[QFrame, QVBoxLayout]:
        frame = QFrame(objectName="controls")
        frame.setFixedWidth(300)
        layout = QVBoxLayout(frame)
        layout.setContentsMargins(14, 14, 14, 14)
        layout.setSpacing(8)
        return frame, layout

    @staticmethod
    def _section(text: str) -> QLabel:
        return QLabel(text, objectName="section")

    @staticmethod
    def _note(text: str) -> QWidget:
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(0, 0, 0, 0)
        label = QLabel(text, objectName="note")
        label.setWordWrap(True)
        lay.addWidget(label)
        lay.addStretch()
        return page

    @staticmethod
    def _form(rows: list[tuple[str, QWidget]]) -> QWidget:
        page = QWidget()
        form = QFormLayout(page)
        form.setContentsMargins(0, 0, 0, 0)
        for text, widget in rows:
            form.addRow(text, widget)
        return page

    @staticmethod
    def _spin(lo: int, hi: int, value: int, step: int = 1) -> QSpinBox:
        s = QSpinBox()
        s.setRange(lo, hi)
        s.setSingleStep(step)
        s.setValue(value)
        return s

    @staticmethod
    def _dspin(lo: float, hi: float, value: float, step: float) -> QDoubleSpinBox:
        s = QDoubleSpinBox()
        s.setRange(lo, hi)
        s.setSingleStep(step)
        s.setDecimals(1)
        s.setValue(value)
        return s

    @staticmethod
    def _image_box(title: str, placeholder: str) -> tuple[QFrame, ClickableLabel]:
        frame = QFrame(objectName="imageBox")
        lay = QVBoxLayout(frame)
        lay.addWidget(QLabel(title, objectName="boxTitle"))
        label = ClickableLabel(placeholder)
        lay.addWidget(label, 1)
        return frame, label

    # ------------------------------------------------------------------ tab 1: thresholding

    def _build_threshold_tab(self) -> QWidget:
        page = QWidget()
        row = QHBoxLayout(page)
        ctrl, lay = self._controls_frame()

        load = QPushButton("Load Image")
        load.clicked.connect(self.on_load_threshold)

        self.t_method = QComboBox()
        self.t_method.addItems(["Optimal", "Otsu", "Spectral", "Local"])

        # one parameter page per method, same order as the combo box
        self.t_params = QStackedWidget()
        self.t_params.addWidget(self._note("No parameters. First guess: the 4 corner pixels are background."))
        self.t_params.addWidget(self._note("No parameters. Tries every threshold and keeps the best split."))
        self.t_classes = QComboBox()
        self.t_classes.addItems(
            [str(n) for n in range(3, 21)]
        )
        self.t_params.addWidget(
            self._form([("Classes", self.t_classes)])
        )
        self.t_block = self._spin(16, 256, 64, 16)
        self.t_inner = QComboBox()
        self.t_inner.addItems(["Otsu", "Optimal", "Spectral"])
        self.t_min_std = self._spin(0, 50, 10)
        self.t_params.addWidget(self._form([("Block size", self.t_block),
                                            ("Inner method", self.t_inner),
                                            ("Min std", self.t_min_std)]))
        self.t_method.currentIndexChanged.connect(self.t_params.setCurrentIndex)

        run = QPushButton("Run")
        run.clicked.connect(self.on_run_threshold)

        lay.addWidget(load)
        lay.addWidget(self._section("Method"))
        lay.addWidget(self.t_method)
        lay.addWidget(self._section("Parameters"))
        lay.addWidget(self.t_params)
        lay.addStretch()
        lay.addWidget(run)

        display = QGridLayout()
        box_o, self.t_original = self._image_box("Original (gray)", "Load an image")
        box_r, self.t_result = self._image_box("Result", "Press Run")
        self.hist_canvas = HistogramCanvas()

        # Threshold matrix
        self.t_threshold_table = QTableWidget()

        self.t_threshold_table.setEditTriggers(
            QAbstractItemView.NoEditTriggers
        )

        self.t_threshold_table.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeToContents
        )

        self.t_threshold_table.verticalHeader().setSectionResizeMode(
            QHeaderView.ResizeToContents
        )

        # Bottom panel with two tabs
        self.t_analysis_tabs = QTabWidget()

        self.t_analysis_tabs.addTab(
            self.hist_canvas, "Histogram"
        )

        self.t_analysis_tabs.addTab(
            self.t_threshold_table, "Local Threshold Matrix"
        )

        hist_box = QFrame(objectName="imageBox")

        QVBoxLayout(hist_box).addWidget(self.t_analysis_tabs)
        display.addWidget(box_o, 0, 0)
        display.addWidget(box_r, 0, 1)
        display.addWidget(hist_box, 1, 0, 1, 2)
        display.setRowStretch(0, 3)
        display.setRowStretch(1, 2)

        row.addWidget(ctrl)
        row.addLayout(display, 1)
        return page

    # ------------------------------------------------------------------ tab 2: segmentation

    def _build_segment_tab(self) -> QWidget:
        page = QWidget()
        row = QHBoxLayout(page)
        ctrl, lay = self._controls_frame()

        load = QPushButton("Load Image")
        load.clicked.connect(self.on_load_segment)

        self.s_method = QComboBox()
        self.s_method.addItems(["K-means", "Region growing", "Agglomerative", "Mean shift"])

        self.s_params = QStackedWidget()
        # K-means
        self.k_k = self._spin(2, 10, 4)
        self.k_xy = QCheckBox("Use position (x, y)")
        self.k_xy_weight = self._dspin(0.1, 2.0, 0.5, 0.1)
        self.k_xy_weight.setEnabled(False)
        self.k_xy.toggled.connect(self.k_xy_weight.setEnabled)
        self.s_params.addWidget(self._form([("k", self.k_k), ("", self.k_xy), ("xy weight", self.k_xy_weight)]))
        # Region growing
        self.r_thr = self._spin(1, 100, 15)
        clear = QPushButton("Clear seeds", objectName="secondary")
        clear.clicked.connect(self.on_clear_seeds)
        self.r_seed_info = QLabel("Click the original image to add seeds. Seeds: 0", objectName="note")
        self.r_seed_info.setWordWrap(True)
        self.s_params.addWidget(self._form([("Threshold", self.r_thr), ("", clear), ("", self.r_seed_info)]))
        # Agglomerative
        self.a_n = self._spin(2, 10, 4)
        self.a_link = QComboBox()
        self.a_link.addItems(["centroid", "single", "complete", "average"])
        self.a_bins = self._spin(4, 16, 8)
        self.s_params.addWidget(self._form([("Clusters", self.a_n), ("Linkage", self.a_link),
                                            ("Bins / channel", self.a_bins)]))
        # Mean shift
        self.m_bw = self._spin(5, 80, 20)
        self.m_xy = QCheckBox("Use position (x, y)")
        self.m_bw_xy = self._spin(10, 200, 40)
        self.m_bw_xy.setEnabled(False)
        self.m_xy.toggled.connect(self.m_bw_xy.setEnabled)
        self.m_sample = self._spin(500, 4000, 2000, 500)
        self.s_params.addWidget(self._form([("Color bandwidth", self.m_bw), ("", self.m_xy),
                                            ("Spatial bandwidth", self.m_bw_xy),
                                            ("Sample size", self.m_sample)]))
        self.s_method.currentIndexChanged.connect(self.s_params.setCurrentIndex)
        self.s_method.currentIndexChanged.connect(self._update_seed_dots)

        run = QPushButton("Run")
        run.clicked.connect(self.on_run_segment)

        lay.addWidget(load)
        lay.addWidget(self._section("Method"))
        lay.addWidget(self.s_method)
        lay.addWidget(self._section("Parameters"))
        lay.addWidget(self.s_params)
        lay.addStretch()
        lay.addWidget(run)

        display = QHBoxLayout()
        box_o, self.s_original = self._image_box("Original", "Load an image")
        box_r, self.s_result = self._image_box("Result", "Press Run")
        self.s_original.clicked.connect(self.on_image_clicked)
        display.addWidget(box_o)
        display.addWidget(box_r)

        row.addWidget(ctrl)
        row.addLayout(display, 1)
        return page

    # ------------------------------------------------------------------ shared helpers

    def _ask_image(self) -> tuple[np.ndarray, str] | None:
        """File dialog → RGB image. Returns (rgb, file name) or None (cancelled / unreadable)."""
        start = str(image_io.IMAGES_DIR) if image_io.IMAGES_DIR.is_dir() else ""
        path, _ = QFileDialog.getOpenFileName(self, "Load image", start, IMAGE_FILTER)
        if not path:
            return None
        try:
            return image_io.load_rgb(path), Path(path).name
        except ValueError as e:
            QMessageBox.critical(self, "Cannot load image", str(e))
            return None

    def _timed(self, fn):
        """Run fn() with a wait cursor; time ONLY the call; show errors in a message box.

        Returns:
            (result, seconds), or None if fn raised.
        """
        QApplication.setOverrideCursor(Qt.WaitCursor)
        QApplication.processEvents()                       # let the cursor change before the long run
        error = None
        try:
            t0 = time.perf_counter()
            result = fn()
            seconds = time.perf_counter() - t0
        except NotImplementedError as e:
            error = (QMessageBox.information, "Not implemented yet", str(e) or "This method is not implemented yet.")
        except Exception as e:                             # show any method error instead of crashing
            traceback.print_exc()
            error = (QMessageBox.critical, "Error", f"{type(e).__name__}: {e}")
        finally:
            QApplication.restoreOverrideCursor()
        if error:
            box, title, text = error
            box(self, title, text)
            return None
        return result, seconds

    def _check_shape(self, arr, shape: tuple[int, ...], what: str) -> bool:
        """True if a method returned an array of the expected shape; otherwise show an error."""
        if isinstance(arr, np.ndarray) and arr.shape == shape:
            return True
        got = arr.shape if isinstance(arr, np.ndarray) else type(arr).__name__
        QMessageBox.critical(self, "Wrong output", f"{what} returned {got}, expected an array of shape {shape}.")
        return False

    # ------------------------------------------------------------------ tab 1 actions

    def on_load_threshold(self) -> None:
        """Load → gray + histogram, computed once and cached."""
        loaded = self._ask_image()
        if loaded is None:
            return
        rgb, name = loaded
        self.t_gray = image_io.to_gray(rgb)
        self.t_hist = image_io.compute_histogram(self.t_gray)
        self.t_original.set_image(self.t_gray)
        self.t_result.clear_image("Press Run")
        self.hist_canvas.set_histogram(self.t_hist)
        self.t_threshold_table.setRowCount(0)
        self.t_threshold_table.setColumnCount(0)

        self.t_analysis_tabs.setCurrentIndex(0)
        h, w = self.t_gray.shape
        self.statusBar().showMessage(f"Loaded {name}  |  {w}×{h}, gray")

    def show_local_thresholds(
    self,
    threshold_map,
    global_mask,
    block_size
):
        rows, cols = threshold_map.shape

        table = self.t_threshold_table

        table.clear()
        table.setRowCount(rows)
        table.setColumnCount(cols)

        table.setHorizontalHeaderLabels(
            [f"C{c + 1}" for c in range(cols)]
        )

        table.setVerticalHeaderLabels(
            [f"R{r + 1}" for r in range(rows)]
        )

        for r in range(rows):

            for c in range(cols):

                thresholds = threshold_map[r, c]

                text = ", ".join(map(str, thresholds))

                if global_mask[r, c]:
                    text += " (G)"

                item = QTableWidgetItem(text)

                item.setTextAlignment(Qt.AlignCenter)

                if global_mask[r, c]:
                    item.setBackground(QColor("#E2E8F0"))
                    source = "Global fallback"
                else:
                    item.setBackground(QColor("#D6F0EE"))
                    source = "Local threshold"

                item.setForeground(QColor("#264653"))

                item.setToolTip(
                    f"{source}\n"
                    f"Thresholds: {thresholds}\n"
                    f"Starting pixel: "
                    f"({r * block_size}, {c * block_size})"
                )

                table.setItem(r, c, item)

        self.t_analysis_tabs.setCurrentIndex(1)

    def on_run_threshold(self) -> None:
        """Run the selected thresholding method on the cached gray image."""
        if self.t_gray is None:
            QMessageBox.information(self, "No image", "Load an image first.")
            return
        gray = self.t_gray
        method = self.t_method.currentText()
        if method == "Optimal":
            fn = lambda: optimal_threshold(gray)
        elif method == "Otsu":
            fn = lambda: otsu_threshold(gray)
        elif method == "Spectral":
            n = int(self.t_classes.currentText())
            fn = lambda: spectral_threshold(gray, n)
        else:
            bs, inner, ms = self.t_block.value(), self.t_inner.currentText(), float(self.t_min_std.value())
            fn = lambda: local_threshold(
                                        gray,
                                        bs,
                                        inner.lower(),
                                        ms,
                                        return_details=True
                                    )

        res = self._timed(fn)
        if res is None:
            return
        value, seconds = res
        if method == "Local":

            out, threshold_map, global_mask = value

            thresholds = []

            self.show_local_thresholds(
                threshold_map,
                global_mask,
                bs
            )

            info = (
                f"block {bs}, inner {inner}, "
                f"min std {ms:g}"
            )
        else:
            T, out = value
            thresholds = [int(t) for t in T] if isinstance(T, (list, tuple)) else [int(T)]
            info = "T = " + ", ".join(map(str, thresholds))
            self.t_threshold_table.setRowCount(0)
            self.t_threshold_table.setColumnCount(0)

            self.t_analysis_tabs.setCurrentIndex(0)
        if not self._check_shape(out, gray.shape, method):
            return
        self.t_result.set_image(out)
        self.hist_canvas.set_thresholds(thresholds)       # reuses the cached bars
        self.statusBar().showMessage(f"{method}  |  {info}  |  {seconds:.3f} s")

    # ------------------------------------------------------------------ tab 2 actions

    def on_load_segment(self) -> None:
        """Load → keep RGB, or 2D gray if the image has no color. Clears the seeds."""
        loaded = self._ask_image()
        if loaded is None:
            return
        rgb, name = loaded
        self.s_img = image_io.to_gray(rgb) if image_io.is_gray(rgb) else rgb
        self.s_original.set_image(self.s_img)
        self.s_result.clear_image("Press Run")
        self.on_clear_seeds()
        h, w = self.s_img.shape[:2]
        kind = "gray" if self.s_img.ndim == 2 else "color"
        self.statusBar().showMessage(f"Loaded {name}  |  {w}×{h}, {kind}")

    def _is_region_growing(self) -> bool:
        return self.s_method.currentText() == "Region growing"

    def _update_seed_dots(self) -> None:
        """Seed dots are only shown while Region growing is selected."""
        self.s_original.set_points(self.seeds if self._is_region_growing() else [])
        self.r_seed_info.setText(f"Click the original image to add seeds. Seeds: {len(self.seeds)}")

    def on_image_clicked(self, x: int, y: int) -> None:
        """Click on the original image → add a seed (Region growing only)."""
        size = self.s_original.image_size()
        if size is None or not self._is_region_growing():
            return
        r = self.s_original.contentsRect()
        pos = widget_to_image_coords(x - r.x(), y - r.y(), r.width(), r.height(), *size)
        if pos is None:
            return                                         # click outside the image
        self.seeds.append(pos)
        self._update_seed_dots()
        self.statusBar().showMessage(f"Seed {len(self.seeds)} at (row {pos[0]}, col {pos[1]})")

    def on_clear_seeds(self) -> None:
        self.seeds.clear()
        self._update_seed_dots()

    def on_run_segment(self) -> None:
        """Run the selected segmentation method on the cached image."""
        if self.s_img is None:
            QMessageBox.information(self, "No image", "Load an image first.")
            return
        img = self.s_img
        method = self.s_method.currentText()
        if method == "K-means":
            k, use_xy, w = self.k_k.value(), self.k_xy.isChecked(), self.k_xy_weight.value()
            fn = lambda: kmeans_segment(img, k, use_xy, w)
        elif method == "Region growing":
            if not self.seeds:
                QMessageBox.information(self, "No seeds", "Click on the original image to add at least one seed.")
                return
            seeds, thr = list(self.seeds), float(self.r_thr.value())
            fn = lambda: region_grow(img, seeds, thr)
        elif method == "Agglomerative":
            n, link, bins = self.a_n.value(), self.a_link.currentText(), self.a_bins.value()
            fn = lambda: agglomerative_segment(img, n, link, bins)
        else:
            bw, use_xy = float(self.m_bw.value()), self.m_xy.isChecked()
            bw_xy, sample = float(self.m_bw_xy.value()), self.m_sample.value()
            fn = lambda: mean_shift_segment(img, bw, use_xy, bw_xy, sample)

        res = self._timed(fn)
        if res is None:
            return
        labels, seconds = res
        if not self._check_shape(labels, img.shape[:2], method):
            return
        region = method == "Region growing"
        out = image_io.labels_to_mean_color(img, labels, 0 if region else None)
        self.s_result.set_image(out)
        present = np.unique(labels)
        n_regions = int((present != 0).sum()) if region else len(present)   # distinct labels (§4)
        self.statusBar().showMessage(f"{method}  |  {n_regions} regions  |  {seconds:.3f} s")
