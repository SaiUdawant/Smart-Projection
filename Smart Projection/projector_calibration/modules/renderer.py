"""
Renderer - fullscreen projector output locked to the extended screen only.

Key Windows behaviour fix:
  Using Qt.Tool | Qt.FramelessWindowHint with an explicit parent (the main
  control panel window) tells the Windows window manager this is a child
  utility window. It will NOT appear in the taskbar, will NOT be mirrored
  to other screens, and focus always returns to the parent (control panel).

  Sequence that reliably places the window on the correct screen:
    1. setParent(main_window, Qt.Tool | Qt.FramelessWindowHint)
    2. move() to target screen top-left
    3. show()
    4. windowHandle().setScreen(target_screen)   <- deferred 80ms
    5. showFullScreen()
    6. parent.raise_() / activateWindow()         <- return focus
"""
from __future__ import annotations
import numpy as np
import cv2
from PyQt5.QtWidgets import QWidget, QLabel, QVBoxLayout, QApplication
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtCore import Qt, QRect, QTimer, pyqtSignal


class ProjectorWindow(QWidget):
    closed_by_user = pyqtSignal()

    def __init__(self, parent: QWidget, screen_index: int = 1):
        # parent= main window  →  Windows treats this as a tool/child window
        # Qt.Tool ensures it never appears in the taskbar or on other screens
        super().__init__(parent, Qt.Tool | Qt.FramelessWindowHint)
        self.setWindowTitle("Projector Output")
        self.setStyleSheet("background-color: black;")

        self._parent_win = parent

        self._label = QLabel(self)
        self._label.setAlignment(Qt.AlignCenter)
        self._label.setStyleSheet("background-color: black;")

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(self._label)

        # GC guard
        self._np_ref: "np.ndarray | None" = None
        self._current_qimg: "QImage | None" = None
        self._frozen: bool = False

        # Resolve target screen
        screens = QApplication.screens()
        if screen_index >= len(screens):
            screen_index = len(screens) - 1
        target = screens[screen_index]
        self._screen_geo: QRect = target.geometry()
        self._out_w: int = self._screen_geo.width()
        self._out_h: int = self._screen_geo.height()

        # Step 1 — move to target screen top-left, then show
        self.move(self._screen_geo.x(), self._screen_geo.y())
        self.resize(self._out_w, self._out_h)
        self.show()

        # Step 2 — deferred: assign screen handle then go fullscreen
        QTimer.singleShot(80, self._go_fullscreen)

    # ------------------------------------------------------------------
    # Placement
    # ------------------------------------------------------------------
    def _go_fullscreen(self):
        handle = self.windowHandle()
        if handle is not None:
            for s in QApplication.screens():
                if s.geometry() == self._screen_geo:
                    handle.setScreen(s)
                    break
        # Re-apply geometry after screen assignment
        self.setGeometry(self._screen_geo)
        self.showFullScreen()
        # Give focus back to the control panel immediately
        QTimer.singleShot(50, self._restore_focus)

    def _restore_focus(self):
        if self._parent_win and self._parent_win.isVisible():
            self._parent_win.raise_()
            self._parent_win.activateWindow()
    # ------------------------------------------------------------------
    # Rendering
    # ------------------------------------------------------------------
    def update_frame(self, bgr_frame: np.ndarray):
        if self._frozen:
            return
        self._render(bgr_frame)

    def force_frame(self, bgr_frame: np.ndarray):
        """Bypass freeze — used for test patterns."""
        self._render(bgr_frame)

    def _render(self, bgr_frame: np.ndarray):
        rgb = np.ascontiguousarray(cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB))
        h, w, ch = rgb.shape
        self._np_ref = rgb
        self._current_qimg = QImage(rgb.data, w, h, ch * w, QImage.Format_RGB888)

        tw = self._label.width() if self._label.width() > 0 else self._out_w
        th = self._label.height() if self._label.height() > 0 else self._out_h

        pixmap = QPixmap.fromImage(self._current_qimg).scaled(
            tw, th, Qt.IgnoreAspectRatio, Qt.SmoothTransformation
        )
        self._label.setPixmap(pixmap)

    # ------------------------------------------------------------------
    # Controls
    # ------------------------------------------------------------------
    def set_frozen(self, frozen: bool):
        self._frozen = frozen

    def is_frozen(self) -> bool:
        return self._frozen

    def set_black(self):
        self._np_ref = None
        self._current_qimg = None
        self._label.clear()
        self._label.setStyleSheet("background-color: black;")

    # ------------------------------------------------------------------
    # Keyboard — only projector window catches these if it somehow gets focus
    # ------------------------------------------------------------------
    def keyPressEvent(self, event):
        if event.key() == Qt.Key_Escape:
            self.closed_by_user.emit()
        elif event.key() == Qt.Key_F:
            self._frozen = not self._frozen
        super().keyPressEvent(event)
