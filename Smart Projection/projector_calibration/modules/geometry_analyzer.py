"""
Geometry Analyzer
==================
Advanced corner and edge detection algorithms that feed into the
display detector for maximum accuracy.

Algorithms implemented:
  1. Harris Corner Detector       - finds strong corners via eigenvalue analysis
  2. Shi-Tomasi (Good Features)   - improved Harris, better for projection corners
  3. FAST Corner Detector         - high-speed corner detection for verification
  4. Hough Line Transform         - finds the 4 dominant lines of the rectangle
  5. Line Intersection            - computes exact corner from line pairs
  6. Douglas-Peucker refinement   - simplifies contour to exact 4-point polygon
  7. Camera-to-Wall Distance      - estimates real-world distance using known
                                    reference (projection width or phone FOV)

All algorithms vote on corner positions. The final corner is the
weighted centroid of all votes — much more robust than any single method.
"""
from __future__ import annotations
import cv2
import numpy as np
import math
from dataclasses import dataclass, field


# ═══════════════════════════════════════════════════════════════════════
# Data structures
# ═══════════════════════════════════════════════════════════════════════

@dataclass
class CornerVote:
    """A single corner position vote from one algorithm."""
    x: float
    y: float
    weight: float       # confidence weight 0-1
    source: str         # algorithm name for debugging


@dataclass
class GeometryResult:
    """Full result from geometry analysis."""
    corners: "np.ndarray | None"        # (4,2) float32 [TL,TR,BR,BL]
    confidence: float
    display_width_px: int               # perspective-corrected
    display_height_px: int
    aspect_ratio: float
    estimated_distance_m: float         # camera-to-wall distance in metres
    estimated_display_width_m: float    # real-world display width in metres
    estimated_display_height_m: float
    hough_lines: list                   # raw Hough lines for debug
    harris_corners: "np.ndarray | None" # raw Harris response for debug
    vote_map: dict                      # per-corner vote lists
    message: str


# ═══════════════════════════════════════════════════════════════════════
# Algorithm 1 — Harris Corner Detector
# ═══════════════════════════════════════════════════════════════════════

def harris_corners(gray: np.ndarray,
                   white_mask: np.ndarray,
                   k: float = 0.04,
                   block_size: int = 5,
                   ksize: int = 3) -> np.ndarray:
    """
    Harris corner response inside the white region boundary.
    Returns (N,2) float32 array of strong corner positions.

    Harris R = det(M) - k * trace(M)^2
    where M is the structure tensor (sum of gradient outer products).
    High R = corner, negative R = edge, near-zero = flat.
    """
    # Only compute inside a dilated white mask boundary
    k_dil = cv2.getStructuringElement(cv2.MORPH_RECT, (30, 30))
    roi_mask = cv2.dilate(white_mask, k_dil)

    gray_roi = gray.copy()
    gray_roi[roi_mask == 0] = 0

    # Harris response
    gray_f = np.float32(gray_roi)
    response = cv2.cornerHarris(gray_f, blockSize=block_size,
                                 ksize=ksize, k=k)

    # Dilate response to find local maxima
    response = cv2.dilate(response, None)

    # Threshold: keep top 1% of response inside mask
    thresh = 0.01 * response[roi_mask > 0].max() if roi_mask.any() else 0.01 * response.max()
    corner_mask = (response > thresh) & (roi_mask > 0)

    ys, xs = np.where(corner_mask)
    if len(xs) == 0:
        return np.empty((0, 2), dtype=np.float32)

    pts = np.column_stack([xs, ys]).astype(np.float32)
    return pts


# ═══════════════════════════════════════════════════════════════════════
# Algorithm 2 — Shi-Tomasi (Good Features to Track)
# ═══════════════════════════════════════════════════════════════════════

def shi_tomasi_corners(gray: np.ndarray,
                       white_mask: np.ndarray,
                       max_corners: int = 50,
                       quality: float = 0.01,
                       min_dist: float = 20.0) -> np.ndarray:
    """
    Shi-Tomasi corners: uses min eigenvalue of structure tensor.
    More stable than Harris for projection boundary corners.
    Returns (N,2) float32 array.
    """
    k_dil = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 25))
    roi_mask = cv2.dilate(white_mask, k_dil)

    pts = cv2.goodFeaturesToTrack(
        gray,
        maxCorners=max_corners,
        qualityLevel=quality,
        minDistance=min_dist,
        mask=roi_mask,
        blockSize=7,
        useHarrisDetector=False,
    )
    if pts is None:
        return np.empty((0, 2), dtype=np.float32)
    return pts.reshape(-1, 2)


# ═══════════════════════════════════════════════════════════════════════
# Algorithm 3 — FAST Corner Detector
# ═══════════════════════════════════════════════════════════════════════

def fast_corners(gray: np.ndarray,
                 white_mask: np.ndarray,
                 threshold: int = 20) -> np.ndarray:
    """
    FAST (Features from Accelerated Segment Test) corners.
    Very fast, good for verifying corner positions.
    Returns (N,2) float32 array.
    """
    k_dil = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 25))
    roi_mask = cv2.dilate(white_mask, k_dil)

    detector = cv2.FastFeatureDetector_create(
        threshold=threshold,
        nonmaxSuppression=True,
    )
    kps = detector.detect(gray, roi_mask)
    if not kps:
        return np.empty((0, 2), dtype=np.float32)
    pts = np.array([[kp.pt[0], kp.pt[1]] for kp in kps], dtype=np.float32)
    return pts


# ═══════════════════════════════════════════════════════════════════════
# Algorithm 4 — Hough Line Transform + Intersection
# ═══════════════════════════════════════════════════════════════════════

def hough_line_corners(edges: np.ndarray,
                       image_shape: tuple) -> "np.ndarray | None":
    """
    Probabilistic Hough Line Transform to find the 4 dominant lines
    of the projection rectangle, then compute their intersections.

    Returns (4,2) float32 corners [TL,TR,BR,BL] or None.
    """
    h, w = image_shape[:2]
    min_line_len = min(w, h) * 0.15
    max_gap = min(w, h) * 0.05

    lines = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 180,
        threshold=40,
        minLineLength=min_line_len,
        maxLineGap=max_gap,
    )
    if lines is None or len(lines) < 4:
        return None

    lines = lines.reshape(-1, 4)

    # Classify lines as horizontal or vertical by angle
    h_lines, v_lines = [], []
    for x1, y1, x2, y2 in lines:
        angle = abs(math.degrees(math.atan2(y2 - y1, x2 - x1)))
        if angle < 30 or angle > 150:
            h_lines.append((x1, y1, x2, y2))
        elif 60 < angle < 120:
            v_lines.append((x1, y1, x2, y2))

    if len(h_lines) < 2 or len(v_lines) < 2:
        return None

    # Cluster horizontal lines into top/bottom
    h_lines_sorted = sorted(h_lines, key=lambda l: (l[1] + l[3]) / 2)
    v_lines_sorted = sorted(v_lines, key=lambda l: (l[0] + l[2]) / 2)

    top_line    = _merge_lines(h_lines_sorted[:len(h_lines_sorted)//2 + 1])
    bottom_line = _merge_lines(h_lines_sorted[len(h_lines_sorted)//2:])
    left_line   = _merge_lines(v_lines_sorted[:len(v_lines_sorted)//2 + 1])
    right_line  = _merge_lines(v_lines_sorted[len(v_lines_sorted)//2:])

    # Compute 4 intersections
    tl = _line_intersection(top_line, left_line)
    tr = _line_intersection(top_line, right_line)
    br = _line_intersection(bottom_line, right_line)
    bl = _line_intersection(bottom_line, left_line)

    if any(p is None for p in [tl, tr, br, bl]):
        return None

    # Validate: all corners must be inside image bounds (with margin)
    margin = 0.05
    for px, py in [tl, tr, br, bl]:
        if not (-w * margin < px < w * (1 + margin) and
                -h * margin < py < h * (1 + margin)):
            return None

    corners = np.array([tl, tr, br, bl], dtype=np.float32)
    return _order_corners_geo(corners)


def _merge_lines(lines: list) -> tuple:
    """Average a group of lines into one representative line."""
    if not lines:
        return (0, 0, 1, 0)
    x1 = np.mean([l[0] for l in lines])
    y1 = np.mean([l[1] for l in lines])
    x2 = np.mean([l[2] for l in lines])
    y2 = np.mean([l[3] for l in lines])
    return (x1, y1, x2, y2)


def _line_intersection(l1: tuple, l2: tuple) -> "tuple | None":
    """
    Compute intersection of two lines defined by two points each.
    Uses homogeneous coordinates for numerical stability.
    """
    x1, y1, x2, y2 = l1
    x3, y3, x4, y4 = l2

    denom = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
    if abs(denom) < 1e-10:
        return None   # parallel lines

    t = ((x1 - x3) * (y3 - y4) - (y1 - y3) * (x3 - x4)) / denom
    x = x1 + t * (x2 - x1)
    y = y1 + t * (y2 - y1)
    return (float(x), float(y))


# ═══════════════════════════════════════════════════════════════════════
# Algorithm 5 — Corner Voting & Fusion
# ═══════════════════════════════════════════════════════════════════════

def _order_corners_geo(pts: np.ndarray) -> np.ndarray:
    """Order 4 points as [TL, TR, BR, BL]."""
    rect = np.zeros((4, 2), dtype=np.float32)
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    diff = np.diff(pts, axis=1).flatten()
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    return rect


def fuse_corner_votes(
    contour_corners: "np.ndarray | None",
    hough_corners: "np.ndarray | None",
    harris_pts: np.ndarray,
    shitomasi_pts: np.ndarray,
    fast_pts: np.ndarray,
    snap_radius: float = 25.0,
) -> "np.ndarray | None":
    """
    Fuse corner estimates from multiple algorithms using weighted voting.

    For each of the 4 corners (TL, TR, BR, BL):
      - Start with contour corner as anchor (weight 1.0)
      - If Hough gives a nearby corner, blend it in (weight 0.8)
      - Count Harris/Shi-Tomasi/FAST points within snap_radius
        and use their centroid as a refinement vote (weight 0.4)

    Returns refined (4,2) float32 corners or None.
    """
    if contour_corners is None and hough_corners is None:
        return None

    # Use whichever is available as the base
    if contour_corners is not None:
        base = contour_corners.copy()
        base_w = 1.0
    else:
        base = hough_corners.copy()
        base_w = 0.8

    refined = np.zeros((4, 2), dtype=np.float32)

    for i in range(4):
        votes_x = [base[i, 0] * base_w]
        votes_y = [base[i, 1] * base_w]
        total_w = base_w

        # Hough vote (if different from base)
        if hough_corners is not None and contour_corners is not None:
            hx, hy = hough_corners[i]
            dist = math.dist((base[i, 0], base[i, 1]), (hx, hy))
            if dist < snap_radius * 2:
                w = 0.8 * max(0.0, 1.0 - dist / (snap_radius * 2))
                votes_x.append(hx * w)
                votes_y.append(hy * w)
                total_w += w

        # Harris/Shi-Tomasi/FAST votes — find nearby points
        for pts, w_base in [(harris_pts, 0.3), (shitomasi_pts, 0.4), (fast_pts, 0.2)]:
            if len(pts) == 0:
                continue
            dists = np.sqrt(
                (pts[:, 0] - base[i, 0])**2 +
                (pts[:, 1] - base[i, 1])**2
            )
            nearby = pts[dists < snap_radius]
            if len(nearby) > 0:
                cx = float(np.mean(nearby[:, 0]))
                cy = float(np.mean(nearby[:, 1]))
                # Weight by proximity
                min_d = float(np.min(dists[dists < snap_radius]))
                w = w_base * max(0.1, 1.0 - min_d / snap_radius)
                votes_x.append(cx * w)
                votes_y.append(cy * w)
                total_w += w

        refined[i, 0] = sum(votes_x) / total_w
        refined[i, 1] = sum(votes_y) / total_w

    return refined


# ═══════════════════════════════════════════════════════════════════════
# Algorithm 6 — Camera-to-Wall Distance Estimation
# ═══════════════════════════════════════════════════════════════════════

# Standard phone camera horizontal FOV (degrees)
# Most modern phones: 60-75°. We use 65° as a safe default.
DEFAULT_HFOV_DEG = 65.0

# Standard projector aspect ratios for reference
KNOWN_ASPECTS = {
    "16:9":  16 / 9,
    "4:3":   4 / 3,
    "16:10": 16 / 10,
    "21:9":  21 / 9,
}


def estimate_distance_and_size(
    corners: np.ndarray,
    image_w: int,
    image_h: int,
    hfov_deg: float = DEFAULT_HFOV_DEG,
    known_display_width_m: float = 0.0,
) -> dict:
    """
    Estimate real-world camera-to-wall distance and display physical size.

    Method:
      The horizontal field of view of the phone camera tells us the
      angular size of the image. If we know the pixel width of the
      detected display and the image width, we can compute the angular
      size of the display. Combined with a known physical width
      (or estimated from standard projector sizes), we get distance.

    Parameters:
      corners              : (4,2) float32 detected corners
      image_w, image_h     : photo dimensions in pixels
      hfov_deg             : phone camera horizontal FOV in degrees
      known_display_width_m: if > 0, use this as reference for distance calc
                             (e.g. user knows their screen is 2.0m wide)

    Returns dict:
      distance_m           : estimated camera-to-wall distance (metres)
      display_width_m      : estimated physical display width (metres)
      display_height_m     : estimated physical display height (metres)
      display_width_px     : perspective-corrected pixel width
      display_height_px    : perspective-corrected pixel height
      aspect_ratio         : width / height
      nearest_standard     : closest standard aspect ratio name
      pixel_per_meter      : pixels per metre (for scale reference)
      tilt_angle_deg       : estimated camera tilt from horizontal
    """
    tl, tr, br, bl = corners.astype(np.float32)

    # Perspective-correct dimensions
    w_top    = math.dist(tl, tr)
    w_bottom = math.dist(bl, br)
    h_left   = math.dist(tl, bl)
    h_right  = math.dist(tr, br)
    disp_w_px = (w_top + w_bottom) / 2.0
    disp_h_px = (h_left + h_right) / 2.0

    if disp_w_px < 1 or disp_h_px < 1:
        return _empty_distance_result()

    aspect = disp_w_px / disp_h_px

    # Angular size of display in image
    hfov_rad = math.radians(hfov_deg)
    # Focal length in pixels (pinhole model)
    f_px = (image_w / 2.0) / math.tan(hfov_rad / 2.0)

    # Angular width of display
    # Centre of display in image
    cx_disp = (tl[0] + tr[0] + br[0] + bl[0]) / 4.0
    # Angular half-width
    half_w_px = disp_w_px / 2.0
    angle_half_w = math.atan(half_w_px / f_px)
    angular_w_rad = 2.0 * angle_half_w

    # Estimate camera tilt from horizontal
    # If top edge is higher than bottom edge in image, camera is tilted up
    top_y  = (tl[1] + tr[1]) / 2.0
    bot_y  = (bl[1] + br[1]) / 2.0
    mid_y  = image_h / 2.0
    tilt_px = mid_y - (top_y + bot_y) / 2.0
    tilt_angle_deg = math.degrees(math.atan(tilt_px / f_px))

    # Distance estimation
    if known_display_width_m > 0:
        # Use known physical width
        distance_m = known_display_width_m / (2.0 * math.tan(angular_w_rad / 2.0))
        display_w_m = known_display_width_m
        display_h_m = display_w_m / aspect
    else:
        # Estimate: assume a typical projector screen width of 2.0m
        # This gives a reasonable distance estimate for most setups
        assumed_w_m = 2.0
        distance_m = assumed_w_m / (2.0 * math.tan(angular_w_rad / 2.0))
        display_w_m = assumed_w_m
        display_h_m = display_w_m / aspect

    # Pixels per metre
    ppm = disp_w_px / display_w_m if display_w_m > 0 else 0.0

    # Find nearest standard aspect ratio
    nearest = min(KNOWN_ASPECTS.items(), key=lambda kv: abs(kv[1] - aspect))

    return {
        "distance_m":          round(distance_m, 2),
        "display_width_m":     round(display_w_m, 3),
        "display_height_m":    round(display_h_m, 3),
        "display_width_px":    int(disp_w_px),
        "display_height_px":   int(disp_h_px),
        "aspect_ratio":        round(aspect, 4),
        "nearest_standard":    nearest[0],
        "nearest_aspect_val":  round(nearest[1], 4),
        "pixel_per_meter":     round(ppm, 1),
        "tilt_angle_deg":      round(tilt_angle_deg, 1),
        "angular_width_deg":   round(math.degrees(angular_w_rad), 2),
    }


def _empty_distance_result() -> dict:
    return {
        "distance_m": 0.0, "display_width_m": 0.0, "display_height_m": 0.0,
        "display_width_px": 0, "display_height_px": 0,
        "aspect_ratio": 0.0, "nearest_standard": "unknown",
        "nearest_aspect_val": 0.0, "pixel_per_meter": 0.0,
        "tilt_angle_deg": 0.0, "angular_width_deg": 0.0,
    }


# ═══════════════════════════════════════════════════════════════════════
# Main analyzer class
# ═══════════════════════════════════════════════════════════════════════

class GeometryAnalyzer:
    """
    Runs all corner/edge detection algorithms and fuses their results.
    Used by DisplayDetector to refine corners after initial quad detection.
    """

    def __init__(self, hfov_deg: float = DEFAULT_HFOV_DEG):
        self.hfov_deg = hfov_deg
        self.known_display_width_m: float = 0.0   # set by user if known

    def analyze(
        self,
        image: np.ndarray,
        gray: np.ndarray,
        white_mask: np.ndarray,
        edges: np.ndarray,
        initial_corners: "np.ndarray | None",
    ) -> GeometryResult:
        """
        Run all algorithms and return a GeometryResult with fused corners
        and distance/size estimates.
        """
        h, w = image.shape[:2]

        # ── Algorithm 1: Harris ───────────────────────────────────────
        harris_pts = harris_corners(gray, white_mask)

        # ── Algorithm 2: Shi-Tomasi ───────────────────────────────────
        st_pts = shi_tomasi_corners(gray, white_mask)

        # ── Algorithm 3: FAST ─────────────────────────────────────────
        fast_pts = fast_corners(gray, white_mask)

        # ── Algorithm 4: Hough Lines ──────────────────────────────────
        hough_c = hough_line_corners(edges, (h, w))

        # ── Algorithm 5: Fuse all votes ───────────────────────────────
        fused = fuse_corner_votes(
            initial_corners, hough_c,
            harris_pts, st_pts, fast_pts,
            snap_radius=max(15.0, min(w, h) * 0.02),
        )

        if fused is None:
            return GeometryResult(
                corners=None, confidence=0.0,
                display_width_px=0, display_height_px=0,
                aspect_ratio=0.0, estimated_distance_m=0.0,
                estimated_display_width_m=0.0, estimated_display_height_m=0.0,
                hough_lines=[], harris_corners=harris_pts,
                vote_map={}, message="Geometry analysis failed",
            )

        # ── Algorithm 6: Distance + size ─────────────────────────────
        dist_info = estimate_distance_and_size(
            fused, w, h,
            hfov_deg=self.hfov_deg,
            known_display_width_m=self.known_display_width_m,
        )

        # Confidence: based on how many algorithms agreed
        algo_count = sum([
            initial_corners is not None,
            hough_c is not None,
            len(harris_pts) > 0,
            len(st_pts) > 0,
            len(fast_pts) > 0,
        ])
        confidence = min(0.5 + algo_count * 0.1, 1.0)

        msg = (
            f"Fused {algo_count}/5 algorithms  |  "
            f"Distance: ~{dist_info['distance_m']}m  |  "
            f"Display: {dist_info['display_width_m']}m x {dist_info['display_height_m']}m  |  "
            f"Aspect: {dist_info['aspect_ratio']} ({dist_info['nearest_standard']})  |  "
            f"Tilt: {dist_info['tilt_angle_deg']}°"
        )

        return GeometryResult(
            corners=fused,
            confidence=confidence,
            display_width_px=dist_info["display_width_px"],
            display_height_px=dist_info["display_height_px"],
            aspect_ratio=dist_info["aspect_ratio"],
            estimated_distance_m=dist_info["distance_m"],
            estimated_display_width_m=dist_info["display_width_m"],
            estimated_display_height_m=dist_info["display_height_m"],
            hough_lines=hough_c.tolist() if hough_c is not None else [],
            harris_corners=harris_pts,
            vote_map={
                "harris_count":    len(harris_pts),
                "shitomasi_count": len(st_pts),
                "fast_count":      len(fast_pts),
                "hough_found":     hough_c is not None,
                "contour_found":   initial_corners is not None,
            },
            message=msg,
        )
