"""
Screen capture module - captures Screen 1 in real time using mss.
"""
from __future__ import annotations
import mss
import numpy as np


class ScreenCapture:
    def __init__(self, monitor_index: int = 1):
        """
        monitor_index: 1 = primary screen, 2 = secondary, etc.
        mss monitor list: index 0 is all-monitors combined.
        """
        self.monitor_index = monitor_index
        self._sct = mss.mss()
        self.monitor = self._get_monitor()

    def _get_monitor(self) -> dict:
        monitors = self._sct.monitors
        if self.monitor_index >= len(monitors):
            # Fall back to primary if requested index doesn't exist
            self.monitor_index = 1
        return self._sct.monitors[self.monitor_index]

    def set_monitor(self, index: int):
        self.monitor_index = index
        self.monitor = self._get_monitor()

    def capture(self) -> np.ndarray:
        """Returns BGR numpy array of the captured screen."""
        screenshot = self._sct.grab(self.monitor)
        # mss returns BGRA; convert to contiguous BGR array
        frame = np.array(screenshot, dtype=np.uint8)
        return np.ascontiguousarray(frame[:, :, :3])

    def get_resolution(self) -> tuple:
        return self.monitor["width"], self.monitor["height"]

    def list_monitors(self) -> list:
        return self._sct.monitors[1:]   # skip index-0 (combined)

    def release(self):
        try:
            self._sct.close()
        except Exception:
            pass
