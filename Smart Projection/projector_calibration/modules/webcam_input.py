"""
Webcam input module - reads frames from the camera observing the projection surface.
"""
from __future__ import annotations
import cv2
import numpy as np
import platform


class WebcamInput:
    def __init__(self, camera_index: int = 0, width: int = 1280, height: int = 720):
        self.camera_index = camera_index
        # Use DSHOW on Windows for lower latency; fallback for other OS
        backend = cv2.CAP_DSHOW if platform.system() == "Windows" else cv2.CAP_ANY
        self._cap = cv2.VideoCapture(camera_index, backend)
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        if not self._cap.isOpened():
            raise RuntimeError(f"Cannot open camera index {camera_index}")

    def read(self) -> "np.ndarray | None":
        """Returns BGR frame or None on failure."""
        ret, frame = self._cap.read()
        return frame if ret else None

    def get_resolution(self) -> tuple:
        w = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        return w, h

    def release(self):
        try:
            self._cap.release()
        except Exception:
            pass
