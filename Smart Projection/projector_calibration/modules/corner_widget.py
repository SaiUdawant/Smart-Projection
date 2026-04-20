"""
CornerPreviewWidget - QLabel subclass that shows the webcam feed and
allows the user to drag the 4 calibration corner handles with the mouse.

Coordinate mapping:
  The webcam frame is scaled to fit the widget (KeepAspectRatio).
  Mouse events are mapped back to webcam-frame coordinates so the
  corners stay accurate regardless of widget size.
"""
from __future__ import annotations
import numpy as np
import cv2
from PyQt5.QtWidgets import QLabel
from PyQt5.QtGui import QImage, QPixmap, QCursor
from PyQt5.QtCore import Qt, QPoint, pyqtSignal


class CornerPreviewWidget(QLabel):
    # Emitted whenever corners are moved by the user
    corners_changed = pyqtSignal(object)   # np.ndarray (4,2) float32

    HANDLE_RADIUS = 12   # px in widget space

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAlignment(Qt.AlignCenter)
        self.setStyleSheet("background-color: #111;")
        self.setMinimumSize(400, 240)
        self.setCursor(QCursor(Qt.CrossCursor))
        self.setMouseTracking(True)

        self._corners: "np.ndarray | None" = None   # (4,2) float32 in frame space
        self._frame_w: int = 1
        self._frame_h: int = 1
        self._drag_idx: int = -1   # which corner is being dragged

        # Cached render offset (letterbox padding inside widget)
        self._offset_x: int = 0
        self._offset_y: int = 0
        self._scale: float = 1.0

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def set_frame(self, bgr_frame: np.ndarray, corners: "np.ndarray | None"):
        """Update the displayed frame and corner positions."""
        self._frame_h, self._frame_w = bgr_frame.shape[:2]
        self._corners = corners.copy() if corners is not None else None
        self._update_scale()

        # Draw overlays
        display = bgr_frame.copy()
        if corners is not None:
            self._draw_corners(display)

        rgb = np.ascontiguousarray(cv2.cvtColor(display, cv2.COLOR_BGR2RGB))
        h, w, ch = rgb.shape
        qimg = QImage(rgb.data, w, h, ch * w, QImage.Format_RGB888)
        qimg._np_ref = rgb
        pixmap = QPixmap.fromImage(qimg).scaled(
            self.width(), self.height(),
            Qt.KeepAspectRatio, Qt.SmoothTransformation
        )
        self.setPixmap(pixmap)

    def get_corners(self) -> "np.ndarray | None":
        return self._corners.copy() if self._corners is not None else None

    # ------------------------------------------------------------------
    # Internal drawing
    # ------------------------------------------------------------------
    def _draw_corners(self, frame: np.ndarray):
        pts = self._corners.astype(np.int32)
        labels = ["TL", "TR", "BR", "BL"]
        cv2.polylines(frame, [pts], isClosed=True, color=(0, 255, 0), thickness=2)
        for i, (x, y) in enumerate(pts):
            color = (0, 255, 255) if i == self._drag_idx else (0, 0, 255)
            r = 14 if i == self._drag_idx else 9
            cv2.circle(frame, (int(x), int(y)), r, color, -1)
            cv2.putText(frame, labels[i], (int(x) + 14, int(y) - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)

    # ------------------------------------------------------------------
    # Coordinate mapping
    # ------------------------------------------------------------------
    def _update_scale(self):
        """Recalculate scale and letterbox offsets."""
        if self._frame_w == 0 or self._frame_h == 0:
            return
        ww, wh = self.width(), self.height()
        scale_x = ww / self._frame_w
        scale_y = wh / self._frame_h
        self._scale = min(scale_x, scale_y)
        rendered_w = int(self._frame_w * self._scale)
        rendered_h = int(self._frame_h * self._scale)
        self._offset_x = (ww - rendered_w) // 2
        self._offset_y = (wh - rendered_h) // 2

    def _widget_to_frame(self, wx: int, wy: int):
        """Convert widget pixel coords to frame pixel coords."""
        fx = (wx - self._offset_x) / self._scale
        fy = (wy - self._offset_y) / self._scale
        fx = max(0, min(fx, self._frame_w - 1))
        fy = max(0, min(fy, self._frame_h - 1))
        return fx, fy

    def _frame_to_widget(self, fx: float, fy: float):
        """Convert frame coords to widget coords."""
        wx = fx * self._scale + self._offset_x
        wy = fy * self._scale + self._offset_y
        return wx, wy

    def _nearest_corner(self, wx: int, wy: int) -> int:
        """Return index of corner within HANDLE_RADIUS of widget point, or -1."""
        if self._corners is None:
            return -1
        for i, (fx, fy) in enumerate(self._corners):
            cwx, cwy = self._frame_to_widget(fx, fy)
            if abs(cwx - wx) <= self.HANDLE_RADIUS and abs(cwy - wy) <= self.HANDLE_RADIUS:
                return i
        return -1

    # ------------------------------------------------------------------
    # Mouse events
    # ------------------------------------------------------------------
    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton and self._corners is not None:
            self._update_scale()
            idx = self._nearest_corner(event.x(), event.y())
            if idx >= 0:
                self._drag_idx = idx
                self.setCursor(QCursor(Qt.ClosedHandCursor))

    def mouseMoveEvent(self, event):
        if self._drag_idx >= 0 and self._corners is not None:
            fx, fy = self._widget_to_frame(event.x(), event.y())
            self._corners[self._drag_idx] = [fx, fy]
            self.corners_changed.emit(self._corners.copy())
        else:
            # Change cursor when hovering over a handle
            idx = self._nearest_corner(event.x(), event.y())
            self.setCursor(QCursor(Qt.OpenHandCursor if idx >= 0 else Qt.CrossCursor))

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.LeftButton and self._drag_idx >= 0:
            self._drag_idx = -1
            self.setCursor(QCursor(Qt.CrossCursor))

    def resizeEvent(self, event):
        self._update_scale()
        super().resizeEvent(event)
