"""
Calibration engine.

Homography direction explained:
  - The phone photo shows the projected image distorted by perspective
    (camera angle, projector throw angle).
  - We detect the 4 corners of that distorted quad in photo space.
  - We want to PRE-WARP the screen capture so that when the projector
    projects it, the distortion cancels out.

  Correct direction:
    H maps: output_rect (flat) -> photo_quad (distorted)
    Apply H to screen capture -> warpPerspective -> send to projector
    Projector projects the pre-distorted image -> surface shows flat image

  Wrong direction (previous bug):
    H maps: photo_quad -> output_rect
    This would just flatten the photo, not pre-distort the screen cast.
"""
from __future__ import annotations
import cv2
import numpy as np


class CalibrationEngine:
    def __init__(self):
        self._homography: "np.ndarray | None" = None
        self._src_corners: "np.ndarray | None" = None
        self._out_w: int = 0
        self._out_h: int = 0

    # ------------------------------------------------------------------
    # Compute homography from detected photo corners
    # ------------------------------------------------------------------
    def compute_homography(
        self,
        src_corners: np.ndarray,
        output_width: int,
        output_height: int,
    ) -> np.ndarray:
        """
        src_corners: (4,2) float32 [TL,TR,BR,BL] in photo/webcam space.
        output_width/height: the target output resolution.

        Computes H: flat_rect -> distorted_quad
        so that warpPerspective(screen_frame, H) pre-corrects the image.
        """
        self._out_w = output_width
        self._out_h = output_height

        # Flat rectangle = what a perfect undistorted projection looks like
        flat = np.array([
            [0,               0              ],
            [output_width-1,  0              ],
            [output_width-1,  output_height-1],
            [0,               output_height-1],
        ], dtype=np.float32)

        # H: flat -> distorted (forward model)
        H, mask = cv2.findHomography(flat, src_corners, cv2.RANSAC, 3.0)
        if H is None:
            H, _ = cv2.findHomography(flat, src_corners)

        self._homography = H
        self._src_corners = src_corners.copy()
        return H

    # ------------------------------------------------------------------
    # Apply correction to a screen capture frame
    # ------------------------------------------------------------------
    def apply_correction(
        self,
        frame: np.ndarray,
        output_width: int,
        output_height: int,
    ) -> np.ndarray:
        """
        Pre-warp the screen capture using the stored homography.
        The frame is first resized to output_width x output_height,
        then warped so the projector's distortion cancels out.
        """
        # Resize to output dimensions first
        if frame.shape[1] != output_width or frame.shape[0] != output_height:
            frame = cv2.resize(frame, (output_width, output_height),
                               interpolation=cv2.INTER_AREA)

        if self._homography is None:
            return frame

        warped = cv2.warpPerspective(
            frame,
            self._homography,
            (output_width, output_height),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0),
        )
        return warped

    # ------------------------------------------------------------------
    # Detect corners from a live webcam frame (legacy path)
    # ------------------------------------------------------------------
    def detect_screen_corners(self, webcam_frame: np.ndarray) -> "np.ndarray | None":
        gray = cv2.cvtColor(webcam_frame, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (7, 7), 0)
        edges = cv2.Canny(blurred, 30, 120)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        edges = cv2.dilate(edges, kernel, iterations=1)
        contours, _ = cv2.findContours(
            edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None
        h, w = webcam_frame.shape[:2]
        min_area = w * h * 0.05
        contours = sorted(contours, key=cv2.contourArea, reverse=True)
        for cnt in contours[:8]:
            if cv2.contourArea(cnt) < min_area:
                continue
            peri = cv2.arcLength(cnt, True)
            approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)
            if len(approx) == 4:
                pts = approx.reshape(4, 2).astype(np.float32)
                return self._order_corners(pts)
        return None

    @staticmethod
    def _order_corners(pts: np.ndarray) -> np.ndarray:
        rect = np.zeros((4, 2), dtype=np.float32)
        s = pts.sum(axis=1)
        rect[0] = pts[np.argmin(s)]
        rect[2] = pts[np.argmax(s)]
        diff = np.diff(pts, axis=1).flatten()
        rect[1] = pts[np.argmin(diff)]
        rect[3] = pts[np.argmax(diff)]
        return rect

    # ------------------------------------------------------------------
    # State
    # ------------------------------------------------------------------
    def has_calibration(self) -> bool:
        return self._homography is not None

    def reset(self):
        self._homography = None
        self._src_corners = None
        self._out_w = 0
        self._out_h = 0

    def get_corners(self) -> "np.ndarray | None":
        return self._src_corners

    def set_corners_manual(self, corners: np.ndarray,
                           output_width: int, output_height: int):
        self.compute_homography(corners, output_width, output_height)

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------
    def save(self, path: str):
        if self._homography is None:
            raise ValueError("No calibration to save.")
        np.savez(path,
                 homography=self._homography,
                 corners=self._src_corners,
                 out_w=np.array([self._out_w]),
                 out_h=np.array([self._out_h]))

    def load(self, path: str):
        data = np.load(path)
        self._homography = data["homography"]
        self._src_corners = data["corners"]
        self._out_w = int(data["out_w"][0]) if "out_w" in data else 0
        self._out_h = int(data["out_h"][0]) if "out_h" in data else 0
