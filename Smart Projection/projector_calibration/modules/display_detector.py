"""
High-Accuracy Display Detector
================================
Pipeline (in order):

1. NOISE REDUCTION          - Bilateral filter
2. WHITE REGION DETECTION   - LAB + HSV fusion mask
3. CANNY EDGE DETECTION     - Auto-tuned thresholds from boundary gradients
4. FUSED MASK               - Canny + white boundary combined
5. CONTOUR QUAD DETECTION   - Multi-epsilon approxPolyDP with scoring
6. GEOMETRY ANALYZER        - Harris + Shi-Tomasi + FAST + Hough voting
7. SUBPIXEL REFINEMENT      - cornerSubPix on gradient image
8. PERSPECTIVE MEASUREMENT  - Dewarp + measure true aspect ratio
9. DISTANCE ESTIMATION      - Camera FOV model for real-world size
"""
from __future__ import annotations
import cv2
import numpy as np
import math
from modules.geometry_analyzer import GeometryAnalyzer


# ═══════════════════════════════════════════════════════════════════════
# Module-level helpers
# ═══════════════════════════════════════════════════════════════════════

def _order_corners(pts: np.ndarray) -> np.ndarray:
    """Order 4 points as [TL, TR, BR, BL]."""
    rect = np.zeros((4, 2), dtype=np.float32)
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    diff = np.diff(pts, axis=1).flatten()
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    return rect


def _angle_deviation(pts: np.ndarray) -> float:
    """Return max deviation from 90° across all 4 corners."""
    max_dev = 0.0
    for i in range(4):
        p0 = pts[(i - 1) % 4].astype(float)
        p1 = pts[i].astype(float)
        p2 = pts[(i + 1) % 4].astype(float)
        v1 = p0 - p1
        v2 = p2 - p1
        n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
        if n1 < 1e-6 or n2 < 1e-6:
            return 180.0
        cos_a = np.dot(v1, v2) / (n1 * n2)
        angle = math.degrees(math.acos(float(np.clip(cos_a, -1.0, 1.0))))
        max_dev = max(max_dev, abs(angle - 90.0))
    return max_dev


def _fix_orientation(image: np.ndarray) -> np.ndarray:
    """Rotate portrait images to landscape."""
    h, w = image.shape[:2]
    if h > w * 1.15:
        image = cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
    return image


def _safe_resize(image: np.ndarray, max_w: int = 1920) -> tuple:
    """Downscale if wider than max_w. Returns (resized, scale_factor)."""
    h, w = image.shape[:2]
    if w <= max_w:
        return image, 1.0
    scale = max_w / w
    resized = cv2.resize(image, (max_w, int(h * scale)), interpolation=cv2.INTER_AREA)
    return resized, scale


# ═══════════════════════════════════════════════════════════════════════
# Step 1 — Noise reduction
# ═══════════════════════════════════════════════════════════════════════

def _denoise(image: np.ndarray) -> np.ndarray:
    """
    Bilateral filter: removes noise while keeping projection boundary sharp.
    Faster than NLM and better edge preservation for this use case.
    """
    return cv2.bilateralFilter(image, d=9, sigmaColor=75, sigmaSpace=75)


# ═══════════════════════════════════════════════════════════════════════
# Step 2 — White region detection
# ═══════════════════════════════════════════════════════════════════════

def _white_region_mask(image: np.ndarray) -> np.ndarray:
    """
    Isolate the projected white region using LAB + HSV fusion.

    Projection surface properties:
      - High luminance (L > adaptive threshold)
      - Low saturation (S < 50 in HSV)
      - High value (V > 120 in HSV)

    Returns binary mask (255 = white region).
    """
    # LAB luminance channel — lighting-invariant
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l_chan = lab[:, :, 0]

    # CLAHE on L for consistent contrast
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    l_eq = clahe.apply(l_chan)

    # Adaptive threshold on L — handles uneven room lighting
    # Block size = 1/8 of image width (odd), minimum 31
    h, w = image.shape[:2]
    block = max(31, (w // 8) | 1)   # ensure odd
    l_thresh = cv2.adaptiveThreshold(
        l_eq, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        block, -10
    )

    # Also apply Otsu as a second vote
    _, l_otsu = cv2.threshold(l_eq, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # HSV saturation + value channels
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    s_chan = hsv[:, :, 1]
    v_chan = hsv[:, :, 2]

    # Low saturation mask (projection is near-white = low S)
    # Use Otsu on saturation to auto-find threshold
    sat_thresh_val, _ = cv2.threshold(s_chan, 0, 255,
                                       cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # Clamp: never go above 60 (room objects can have low sat too)
    sat_thresh_val = min(sat_thresh_val, 60)
    low_sat = (s_chan < sat_thresh_val).astype(np.uint8) * 255

    # High value mask
    high_val = (v_chan > 100).astype(np.uint8) * 255

    # Fuse: (adaptive_L OR otsu_L) AND low_sat AND high_val
    l_combined = cv2.bitwise_or(l_thresh, l_otsu)
    mask = cv2.bitwise_and(l_combined, low_sat)
    mask = cv2.bitwise_and(mask, high_val)

    # Morphological cleanup
    k_close = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
    k_open  = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k_close)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  k_open)

    return mask


# ═══════════════════════════════════════════════════════════════════════
# Step 3 — Tuned Canny edge detection
# ═══════════════════════════════════════════════════════════════════════

def _canny_on_region(gray: np.ndarray, white_mask: np.ndarray) -> np.ndarray:
    """
    Run Canny edge detection with auto-tuned thresholds.

    Thresholds are computed from the gradient magnitude distribution
    INSIDE the white region boundary — not the whole image.
    This avoids being thrown off by high-contrast room objects.
    """
    # Slightly blur to reduce noise before gradient
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    # Compute gradient magnitude (Sobel)
    gx = cv2.Sobel(blurred, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(blurred, cv2.CV_64F, 0, 1, ksize=3)
    mag = np.sqrt(gx**2 + gy**2).astype(np.uint8)

    # Sample gradient values near the white region boundary
    # (dilated mask XOR eroded mask = boundary ring)
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (21, 21))
    dilated  = cv2.dilate(white_mask, k, iterations=1)
    eroded   = cv2.erode(white_mask,  k, iterations=1)
    boundary = cv2.bitwise_xor(dilated, eroded)

    boundary_grads = mag[boundary > 0]
    if len(boundary_grads) > 100:
        lo = float(np.percentile(boundary_grads, 10))
        hi = float(np.percentile(boundary_grads, 85))
    else:
        # Fallback: use whole-image median method
        med = float(np.median(blurred))
        lo = max(10.0, 0.33 * med)
        hi = min(255.0, 1.33 * med)

    # Clamp to sensible range
    lo = max(10.0, min(lo, 80.0))
    hi = max(lo * 2, min(hi, 220.0))

    edges = cv2.Canny(blurred, lo, hi, apertureSize=3, L2gradient=True)
    return edges


# ═══════════════════════════════════════════════════════════════════════
# Step 4 — Fused mask (Canny + white region boundary)
# ═══════════════════════════════════════════════════════════════════════

def _fused_mask(edges: np.ndarray, white_mask: np.ndarray) -> np.ndarray:
    """
    Combine Canny edges with the white region boundary.
    The white region boundary gives the coarse shape;
    Canny gives the precise edge location.
    """
    # White region boundary (gradient of the mask)
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    dilated = cv2.dilate(white_mask, k)
    eroded  = cv2.erode(white_mask,  k)
    boundary = cv2.bitwise_xor(dilated, eroded)

    # Dilate Canny edges to bridge small gaps
    k_edge = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    edges_d = cv2.dilate(edges, k_edge, iterations=2)

    # Fuse: OR of both signals
    fused = cv2.bitwise_or(edges_d, boundary)

    # Final close to seal the rectangle outline
    k_close = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
    fused = cv2.morphologyEx(fused, cv2.MORPH_CLOSE, k_close)

    return fused


# ═══════════════════════════════════════════════════════════════════════
# Step 5 — Contour → quad detection
# ═══════════════════════════════════════════════════════════════════════

def _find_quad(binary: np.ndarray, gray: np.ndarray,
               min_area: float) -> "tuple | None":
    """
    Find the best quadrilateral in the binary mask.
    Returns (ordered_corners_float32, confidence) or None.
    """
    contours, _ = cv2.findContours(
        binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    frame_area = binary.shape[0] * binary.shape[1]
    contours = sorted(contours, key=cv2.contourArea, reverse=True)

    best = None
    best_score = -1.0

    for cnt in contours[:15]:
        area = cv2.contourArea(cnt)
        if area < min_area:
            break   # sorted descending, no point continuing

        peri = cv2.arcLength(cnt, True)
        if peri < 10:
            continue

        for eps in [0.008, 0.01, 0.015, 0.02, 0.025, 0.03, 0.04, 0.05]:
            approx = cv2.approxPolyDP(cnt, eps * peri, True)
            if len(approx) != 4:
                continue

            pts = approx.reshape(4, 2).astype(np.float32)

            # Must be convex
            if not cv2.isContourConvex(approx):
                continue

            ordered = _order_corners(pts)
            ang_dev = _angle_deviation(ordered)

            # Reject if any angle deviates more than 35° from 90°
            if ang_dev > 35.0:
                continue

            # Solidity
            hull = cv2.convexHull(cnt)
            hull_area = cv2.contourArea(hull)
            solidity = area / hull_area if hull_area > 0 else 0.0

            # Score: lower angle deviation = better, higher solidity = better
            area_ratio = min(area / frame_area, 1.0)
            angle_score = 1.0 - (ang_dev / 35.0)
            score = 0.45 * solidity + 0.35 * angle_score + 0.20 * area_ratio

            if score > best_score:
                best_score = score
                best = (ordered, score)
            break   # found valid quad for this contour, move to next

    return best


# ═══════════════════════════════════════════════════════════════════════
# Step 6 — Subpixel corner refinement
# ═══════════════════════════════════════════════════════════════════════

def _refine_subpixel(gray: np.ndarray, corners: np.ndarray) -> np.ndarray:
    """
    Refine corners to subpixel accuracy using cornerSubPix.
    Uses gradient image for sharper response at projection boundary.
    """
    # Gradient magnitude as the "image" for cornerSubPix
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad = cv2.magnitude(gx, gy)
    grad = cv2.normalize(grad, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    criteria = (
        cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
        80, 0.0001
    )
    pts = corners.reshape(-1, 1, 2).astype(np.float32)
    try:
        refined = cv2.cornerSubPix(grad, pts, (15, 15), (-1, -1), criteria)
        return refined.reshape(4, 2)
    except Exception:
        return corners


# ═══════════════════════════════════════════════════════════════════════
# Step 7 — Perspective-correct size measurement
# ═══════════════════════════════════════════════════════════════════════

def _dewarp_and_measure(image: np.ndarray,
                        corners: np.ndarray) -> tuple:
    """
    Dewarp the detected quad to a flat rectangle.
    Measure the dewarped dimensions — these are the TRUE physical proportions.

    Returns (width_px, height_px, dewarped_bgr).
    """
    tl, tr, br, bl = corners.astype(np.float32)

    # Use max of opposite sides for output dimensions
    w = int(max(math.dist(tl, tr), math.dist(bl, br)))
    h = int(max(math.dist(tl, bl), math.dist(tr, br)))

    if w < 20 or h < 20:
        return 0, 0, None

    dst = np.array([
        [0,     0    ],
        [w - 1, 0    ],
        [w - 1, h - 1],
        [0,     h - 1],
    ], dtype=np.float32)

    M = cv2.getPerspectiveTransform(corners.astype(np.float32), dst)
    dewarped = cv2.warpPerspective(image, M, (w, h),
                                   flags=cv2.INTER_LANCZOS4)
    return w, h, dewarped


# ═══════════════════════════════════════════════════════════════════════
# Step 8 — Dewarped image validation
# ═══════════════════════════════════════════════════════════════════════

def _validate_dewarped(dewarped: np.ndarray) -> float:
    """
    Check that the dewarped region looks like a projection surface:
    - High mean brightness (projection is bright)
    - Low std deviation (uniform — not a wall with furniture)
    Returns a quality score 0.0–1.0.
    """
    if dewarped is None:
        return 0.0
    gray = cv2.cvtColor(dewarped, cv2.COLOR_BGR2GRAY)
    mean_val = float(np.mean(gray))
    std_val  = float(np.std(gray))

    # Bright: mean > 100 is good, > 160 is excellent
    brightness_score = min(mean_val / 160.0, 1.0)
    # Uniform: std < 30 is good (projection content varies, but boundary is uniform)
    # We check the border strip only
    border = 10
    h, w = gray.shape
    if h > border * 3 and w > border * 3:
        top    = gray[:border, :]
        bottom = gray[-border:, :]
        left   = gray[:, :border]
        right  = gray[:, -border:]
        border_pixels = np.concatenate([
            top.flatten(), bottom.flatten(),
            left.flatten(), right.flatten()
        ])
        border_std = float(np.std(border_pixels))
        uniformity_score = max(0.0, 1.0 - border_std / 60.0)
    else:
        uniformity_score = 0.5

    return 0.6 * brightness_score + 0.4 * uniformity_score


# ═══════════════════════════════════════════════════════════════════════
# Main class
# ═══════════════════════════════════════════════════════════════════════

class DisplayDetector:
    def __init__(self):
        self.last_corners: "np.ndarray | None" = None
        self.last_pixel_w: int = 0
        self.last_pixel_h: int = 0
        self.last_aspect: float = 0.0
        self.last_confidence: float = 0.0
        self.last_annotated: "np.ndarray | None" = None
        self.last_dewarped: "np.ndarray | None" = None
        self.last_geometry: "dict | None" = None   # distance/size info

        # Debug images
        self.debug_white_mask: "np.ndarray | None" = None
        self.debug_edges: "np.ndarray | None" = None
        self.debug_fused: "np.ndarray | None" = None

        # Geometry analyzer (Harris + Shi-Tomasi + FAST + Hough + distance)
        self._geo = GeometryAnalyzer(hfov_deg=65.0)

    def set_known_display_width(self, width_m: float):
        """
        Optionally set the known physical display width in metres.
        Improves distance estimation accuracy significantly.
        e.g. set_known_display_width(2.0) for a 2-metre wide screen.
        """
        self._geo.known_display_width_m = width_m

    def set_camera_fov(self, hfov_deg: float):
        """Set phone camera horizontal FOV. Default 65°."""
        self._geo.hfov_deg = hfov_deg

    # ------------------------------------------------------------------
    def detect(self, image: np.ndarray) -> dict:
        """
        Full detection pipeline. Returns dict:
          success, corners, pixel_w, pixel_h, aspect_ratio,
          annotated, dewarped, message, confidence
        """
        # ── Orientation + resize ──────────────────────────────────────
        image = _fix_orientation(image)
        image, scale = _safe_resize(image, max_w=1920)
        annotated = image.copy()
        h, w = image.shape[:2]
        min_area = w * h * 0.025   # at least 2.5% of frame

        # ── Step 1: Noise reduction ───────────────────────────────────
        clean = _denoise(image)
        gray  = cv2.cvtColor(clean, cv2.COLOR_BGR2GRAY)

        # ── Step 2: White region mask ─────────────────────────────────
        white_mask = _white_region_mask(clean)
        self.debug_white_mask = white_mask

        # ── Step 3: Canny on region ───────────────────────────────────
        edges = _canny_on_region(gray, white_mask)
        self.debug_edges = edges

        # ── Step 4: Fused mask ────────────────────────────────────────
        fused = _fused_mask(edges, white_mask)
        self.debug_fused = fused

        # ── Step 5: Quad detection ────────────────────────────────────
        # Primary: fused mask
        result = _find_quad(fused, gray, min_area)

        # Fallback A: white mask alone
        if result is None:
            result = _find_quad(white_mask, gray, min_area)

        # Fallback B: Canny alone (multiple blur scales)
        if result is None:
            for blur_k in [3, 5, 7, 11]:
                blurred = cv2.GaussianBlur(gray, (blur_k, blur_k), 0)
                med = float(np.median(blurred))
                lo  = max(10.0, 0.25 * med)
                hi  = min(220.0, 1.5 * med)
                e   = cv2.Canny(blurred, lo, hi, L2gradient=True)
                k   = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
                e   = cv2.dilate(e, k, iterations=2)
                result = _find_quad(e, gray, min_area)
                if result is not None:
                    break

        if result is None:
            self._draw_fail(annotated)
            return self._fail(annotated,
                "No display detected.\n"
                "Tips: ensure the full white projection rectangle is visible, "
                "darken the room slightly, hold phone steady.")

        corners_raw, quad_score = result

        # ── Step 6: Geometry analyzer (Harris+Shi-Tomasi+FAST+Hough) ─
        geo = self._geo.analyze(image, gray, white_mask, edges, corners_raw)

        # Use fused corners if geometry analyzer succeeded, else raw
        if geo.corners is not None:
            corners_fused = geo.corners
            combined_score = 0.5 * quad_score + 0.5 * geo.confidence
        else:
            corners_fused = corners_raw
            combined_score = quad_score * 0.8

        # ── Step 7: Subpixel refinement ───────────────────────────────
        corners = _refine_subpixel(gray, corners_fused)

        # ── Step 8: Perspective-correct measurement ───────────────────
        pw, ph, dewarped = _dewarp_and_measure(image, corners)
        if pw == 0 or ph == 0:
            return self._fail(annotated, "Size measurement failed — retake photo")

        aspect = pw / ph

        # ── Step 9: Validation ────────────────────────────────────────
        if not (0.35 < aspect < 3.8):
            return self._fail(annotated,
                f"Detected aspect {aspect:.2f} is unrealistic — retake photo")

        dw_quality = _validate_dewarped(dewarped)
        confidence = min(0.6 * combined_score + 0.4 * dw_quality, 1.0)

        # ── Store results ─────────────────────────────────────────────
        self.last_corners    = corners
        self.last_pixel_w    = pw
        self.last_pixel_h    = ph
        self.last_aspect     = aspect
        self.last_confidence = confidence
        self.last_dewarped   = dewarped
        self.last_geometry   = {
            "distance_m":       geo.estimated_distance_m,
            "display_width_m":  geo.estimated_display_width_m,
            "display_height_m": geo.estimated_display_height_m,
            "tilt_angle_deg":   0.0,
            "vote_map":         geo.vote_map,
            "geo_message":      geo.message,
        }

        # ── Draw overlay ──────────────────────────────────────────────
        pts = corners.astype(np.int32)
        cv2.polylines(annotated, [pts], True, (0, 255, 0), 3)
        labels = ["TL", "TR", "BR", "BL"]
        for i, (x, y) in enumerate(pts):
            cx, cy = int(x), int(y)
            cv2.circle(annotated, (cx, cy), 14, (0, 0, 0), -1)
            cv2.circle(annotated, (cx, cy), 12, (0, 80, 255), -1)
            cv2.circle(annotated, (cx, cy), 12, (255, 255, 255), 2)
            cv2.putText(annotated, labels[i],
                        (cx + 16, cy - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 80), 2)

        # Draw Harris corners as small dots (debug)
        if geo.harris_corners is not None and len(geo.harris_corners) > 0:
            for hx, hy in geo.harris_corners[:30]:
                cv2.circle(annotated, (int(hx), int(hy)), 3, (255, 100, 0), -1)

        # White mask tint
        tint = annotated.copy()
        tint[white_mask > 0] = (
            tint[white_mask > 0] * 0.7 + np.array([0, 60, 0]) * 0.3
        ).astype(np.uint8)
        annotated = cv2.addWeighted(annotated, 0.7, tint, 0.3, 0)

        # Status bar — two lines
        conf_pct = int(confidence * 100)
        cv2.rectangle(annotated, (0, 0), (w, 70), (0, 0, 0), -1)
        txt_color = (0, 255, 80) if confidence >= 0.7 else (0, 200, 255)
        cv2.putText(annotated,
                    f"Display: {pw}x{ph}px  Aspect: {aspect:.4f}  Conf: {conf_pct}%  "
                    f"Algos: {geo.vote_map.get('harris_count',0)}H "
                    f"{geo.vote_map.get('shitomasi_count',0)}ST "
                    f"{geo.vote_map.get('fast_count',0)}F "
                    f"{'Hough:OK' if geo.vote_map.get('hough_found') else 'Hough:--'}",
                    (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.58, txt_color, 2)
        cv2.putText(annotated,
                    f"Dist: ~{geo.estimated_distance_m}m  "
                    f"Size: {geo.estimated_display_width_m}m x {geo.estimated_display_height_m}m",
                    (8, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (180, 220, 255), 2)

        self.last_annotated = annotated
        msg = (
            f"Display: {pw}x{ph}px  Aspect: {aspect:.4f}  Conf: {conf_pct}%  |  "
            f"Est. distance: ~{geo.estimated_distance_m}m  |  "
            f"Physical size: {geo.estimated_display_width_m}m x {geo.estimated_display_height_m}m"
        )
        return {
            "success":      True,
            "corners":      corners,
            "pixel_w":      pw,
            "pixel_h":      ph,
            "aspect_ratio": aspect,
            "annotated":    annotated,
            "dewarped":     dewarped,
            "message":      msg,
            "confidence":   confidence,
            "geometry":     self.last_geometry,
        }

    # ------------------------------------------------------------------
    def compute_output_size(self, screen_w: int, screen_h: int) -> tuple:
        """
        Fit the detected display aspect ratio inside the projector screen.
        Returns (out_w, out_h) with even dimensions.
        """
        if self.last_aspect <= 0:
            return screen_w, screen_h

        a = self.last_aspect   # w/h

        # Try fitting by width first
        ow = screen_w
        oh = int(round(ow / a))
        if oh > screen_h:
            # Doesn't fit — fit by height instead
            oh = screen_h
            ow = int(round(oh * a))

        # Ensure even
        ow = ow - (ow % 2)
        oh = oh - (oh % 2)
        return max(ow, 2), max(oh, 2)

    # ------------------------------------------------------------------
    def _fail(self, annotated, message):
        return {
            "success": False, "corners": None,
            "pixel_w": 0, "pixel_h": 0,
            "aspect_ratio": 0.0, "annotated": annotated,
            "dewarped": None, "message": message,
            "confidence": 0.0, "geometry": None,
        }

    def _draw_fail(self, annotated):
        h, w = annotated.shape[:2]
        cv2.rectangle(annotated, (0, 0), (w, 50), (0, 0, 0), -1)
        cv2.putText(annotated,
                    "No display detected — ensure full white rectangle is visible",
                    (8, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 80, 255), 2)
