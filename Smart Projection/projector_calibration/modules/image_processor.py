"""
Image processing module - brightness/contrast, gamma, color temperature,
zoom/pan, and diagnostic overlays.
"""
from __future__ import annotations
import cv2
import numpy as np


class ImageProcessor:
    def __init__(self):
        self.brightness: int = 0        # -100 to 100
        self.contrast: float = 1.0      # 0.5 to 2.0
        self.gamma: float = 1.0         # 0.3 to 3.0
        self.color_temp: int = 0        # -100 (cool/blue) to 100 (warm/red)
        self.zoom: float = 1.0          # 1.0 to 3.0
        self.pan_x: int = 0             # pixels, applied after zoom
        self.pan_y: int = 0

        self._gamma_lut: np.ndarray = self._build_gamma_lut(1.0)

    # ------------------------------------------------------------------
    # LUT
    # ------------------------------------------------------------------
    def _build_gamma_lut(self, gamma: float) -> np.ndarray:
        inv = 1.0 / max(gamma, 0.01)
        table = np.array(
            [((i / 255.0) ** inv) * 255 for i in range(256)], dtype=np.uint8
        )
        return table

    def _set_gamma(self, gamma: float):
        if gamma != self.gamma:
            self.gamma = gamma
            self._gamma_lut = self._build_gamma_lut(gamma)

    # ------------------------------------------------------------------
    # Main pipeline
    # ------------------------------------------------------------------
    def adjust(self, frame: np.ndarray) -> np.ndarray:
        """Apply all image adjustments in order."""
        out = frame

        # Brightness + contrast
        if self.brightness != 0 or self.contrast != 1.0:
            out = cv2.convertScaleAbs(out, alpha=self.contrast, beta=self.brightness)

        # Gamma
        if self.gamma != 1.0:
            out = cv2.LUT(out, self._gamma_lut)

        # Color temperature: shift R and B channels
        if self.color_temp != 0:
            out = out.astype(np.int16)
            shift = int(self.color_temp * 0.4)   # max ~40 DN shift
            out[:, :, 2] = np.clip(out[:, :, 2] + shift, 0, 255)   # R
            out[:, :, 0] = np.clip(out[:, :, 0] - shift, 0, 255)   # B
            out = out.astype(np.uint8)

        # Zoom + pan
        if self.zoom != 1.0 or self.pan_x != 0 or self.pan_y != 0:
            out = self._apply_zoom_pan(out)

        return np.ascontiguousarray(out)

    def _apply_zoom_pan(self, frame: np.ndarray) -> np.ndarray:
        h, w = frame.shape[:2]
        z = max(self.zoom, 1.0)
        # Crop region size
        cw = int(w / z)
        ch = int(h / z)
        # Center offset + pan
        cx = (w - cw) // 2 + self.pan_x
        cy = (h - ch) // 2 + self.pan_y
        # Clamp so we never go out of bounds
        cx = max(0, min(cx, w - cw))
        cy = max(0, min(cy, h - ch))
        cropped = frame[cy:cy + ch, cx:cx + cw]
        return cv2.resize(cropped, (w, h), interpolation=cv2.INTER_LINEAR)

    def set_gamma(self, gamma: float):
        self._set_gamma(gamma)

    # ------------------------------------------------------------------
    # Test patterns
    # ------------------------------------------------------------------
    def generate_test_pattern(self, width: int, height: int, pattern: str) -> np.ndarray:
        """
        pattern: 'grid' | 'crosshair' | 'colorbars' | 'white' | 'black'
        Returns a BGR frame of the given size.
        """
        if pattern == "white":
            return np.full((height, width, 3), 255, dtype=np.uint8)
        if pattern == "black":
            return np.zeros((height, width, 3), dtype=np.uint8)
        if pattern == "colorbars":
            return self._color_bars(width, height)
        if pattern == "crosshair":
            return self._crosshair(width, height)
        # default: grid
        return self._grid(width, height)

    def _grid(self, w: int, h: int) -> np.ndarray:
        img = np.zeros((h, w, 3), dtype=np.uint8)
        step_x = w // 12
        step_y = h // 8
        for x in range(0, w, step_x):
            cv2.line(img, (x, 0), (x, h), (0, 200, 0), 1)
        for y in range(0, h, step_y):
            cv2.line(img, (0, y), (w, y), (0, 200, 0), 1)
        # Border
        cv2.rectangle(img, (0, 0), (w - 1, h - 1), (0, 255, 0), 2)
        # Center crosshair
        cv2.line(img, (w // 2, 0), (w // 2, h), (0, 100, 255), 1)
        cv2.line(img, (0, h // 2), (w, h // 2), (0, 100, 255), 1)
        cv2.putText(img, f"{w}x{h}", (10, h - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2)
        return img

    def _crosshair(self, w: int, h: int) -> np.ndarray:
        img = np.zeros((h, w, 3), dtype=np.uint8)
        cx, cy = w // 2, h // 2
        cv2.line(img, (cx, 0), (cx, h), (255, 255, 255), 2)
        cv2.line(img, (0, cy), (w, cy), (255, 255, 255), 2)
        cv2.circle(img, (cx, cy), min(w, h) // 8, (0, 255, 255), 2)
        cv2.circle(img, (cx, cy), min(w, h) // 4, (0, 200, 200), 1)
        # Corner markers
        sz = 40
        for px, py in [(0, 0), (w - 1, 0), (w - 1, h - 1), (0, h - 1)]:
            cv2.circle(img, (px, py), sz, (0, 0, 255), 2)
        cv2.rectangle(img, (0, 0), (w - 1, h - 1), (100, 100, 100), 1)
        return img

    def _color_bars(self, w: int, h: int) -> np.ndarray:
        colors = [
            (255, 255, 255),  # white
            (0, 255, 255),    # yellow
            (255, 255, 0),    # cyan
            (0, 255, 0),      # green
            (255, 0, 255),    # magenta
            (0, 0, 255),      # red
            (255, 0, 0),      # blue
            (0, 0, 0),        # black
        ]
        img = np.zeros((h, w, 3), dtype=np.uint8)
        bar_w = w // len(colors)
        for i, c in enumerate(colors):
            x1 = i * bar_w
            x2 = x1 + bar_w if i < len(colors) - 1 else w
            img[:, x1:x2] = c
        return img

    # ------------------------------------------------------------------
    # Overlays
    # ------------------------------------------------------------------
    def draw_corner_overlay(
        self,
        frame: np.ndarray,
        corners: "np.ndarray | None",
        color: tuple = (0, 255, 0),
        active_idx: int = -1,
    ) -> np.ndarray:
        """Draws detected corners. active_idx highlights the dragged corner."""
        if corners is None:
            return frame
        out = frame.copy()
        pts = corners.astype(np.int32)
        cv2.polylines(out, [pts], isClosed=True, color=color, thickness=2)
        labels = ["TL", "TR", "BR", "BL"]
        for i, (x, y) in enumerate(pts):
            dot_color = (0, 255, 255) if i == active_idx else (0, 0, 255)
            radius = 12 if i == active_idx else 8
            cv2.circle(out, (int(x), int(y)), radius, dot_color, -1)
            cv2.putText(out, labels[i], (int(x) + 14, int(y) - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        return out

    def draw_status(self, frame: np.ndarray, calibrated: bool, fps: float) -> np.ndarray:
        out = frame.copy()
        status = "CALIBRATED" if calibrated else "UNCALIBRATED"
        color = (0, 200, 0) if calibrated else (0, 140, 255)
        cv2.rectangle(out, (0, 0), (frame.shape[1], 32), (20, 20, 20), -1)
        cv2.putText(out, f"{status}  |  FPS: {fps:.1f}",
                    (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2)
        return out
