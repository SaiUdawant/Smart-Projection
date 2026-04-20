"""
Projector Calibration - Control Panel
"""
from __future__ import annotations
import time
import io
import cv2
import numpy as np
import qrcode

from PyQt5.QtWidgets import (
    QMainWindow, QWidget, QHBoxLayout, QVBoxLayout, QLabel,
    QPushButton, QSlider, QGroupBox, QComboBox, QSizePolicy,
    QApplication, QMessageBox, QFileDialog, QScrollArea,
    QFrame, QLineEdit,
)
from PyQt5.QtCore import Qt, QTimer, pyqtSignal, QObject
from PyQt5.QtGui import QImage, QPixmap, QKeySequence
from PyQt5.QtWidgets import QShortcut

from modules.screen_capture import ScreenCapture
from modules.calibration import CalibrationEngine
from modules.image_processor import ImageProcessor
from modules.renderer import ProjectorWindow
from modules.display_detector import DisplayDetector
from modules.corner_widget import CornerPreviewWidget
from modules.esp32_cam import ESP32CamClient
from mobile_cam_server import MobileCamServer


class _Bridge(QObject):
    image_received = pyqtSignal(object)


class _FullscreenViewer(QWidget):
    """
    Fullscreen image viewer that shows the detected photo at its
    actual detected pixel dimensions with the bounding box overlay.
    Press Escape or click the close button to dismiss.
    """
    def __init__(self, image: "np.ndarray", corners: "np.ndarray | None",
                 pixel_w: int, pixel_h: int, aspect: float,
                 confidence: float, parent=None):
        super().__init__(parent, Qt.Window | Qt.FramelessWindowHint)
        self.setWindowTitle("Detected Display — Full Screen View")
        self.setStyleSheet("background:#0a0a0a;")

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        # ── Top bar ──────────────────────────────────────────────────
        bar = QWidget()
        bar.setFixedHeight(38)
        bar.setStyleSheet("background:#111;border-bottom:1px solid #222;")
        bar_row = QHBoxLayout(bar)
        bar_row.setContentsMargins(12, 0, 8, 0)

        conf_pct = int(confidence * 100)
        conf_color = "#69f0ae" if confidence >= 0.7 else "#ffcc02"
        info_lbl = QLabel(
            f"Detected: {pixel_w} × {pixel_h} px  |  "
            f"Aspect: {aspect:.4f}  |  Confidence: {conf_pct}%"
        )
        info_lbl.setStyleSheet(f"color:{conf_color};font-size:12px;font-weight:bold;")
        bar_row.addWidget(info_lbl)
        bar_row.addStretch()

        close_btn = QPushButton("✕  Close  [Esc]")
        close_btn.setFixedHeight(26)
        close_btn.setStyleSheet(
            "QPushButton { background:#c62828;color:white;border:none;"
            "border-radius:4px;padding:2px 12px;font-size:11px;font-weight:bold; }"
            "QPushButton:hover { background:#e53935; }"
        )
        close_btn.clicked.connect(self.close)
        bar_row.addWidget(close_btn)
        layout.addWidget(bar)

        # ── Image area ───────────────────────────────────────────────
        self._img_label = QLabel()
        self._img_label.setAlignment(Qt.AlignCenter)
        self._img_label.setStyleSheet("background:#0a0a0a;")
        self._img_label.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        layout.addWidget(self._img_label)

        # ── Bottom info bar ──────────────────────────────────────────
        bot = QWidget()
        bot.setFixedHeight(28)
        bot.setStyleSheet("background:#111;border-top:1px solid #222;")
        bot_row = QHBoxLayout(bot)
        bot_row.setContentsMargins(12, 0, 12, 0)
        hint = QLabel("Scroll to zoom  ·  Image shown at detected size with bounding box  ·  Press Esc to close")
        hint.setStyleSheet("color:#555;font-size:10px;")
        bot_row.addWidget(hint)
        layout.addWidget(bot)

        # Build annotated image
        self._annotated = self._build_annotated(image, corners, pixel_w, pixel_h)
        self._zoom = 1.0

        # Show maximized on primary screen
        screens = QApplication.screens()
        geo = screens[0].availableGeometry()
        self.setGeometry(geo)
        self.showMaximized()

        # Render after layout is settled
        QTimer.singleShot(50, self._render)

    def _build_annotated(self, image, corners, pixel_w, pixel_h):
        """Draw bounding box and size annotation on the image."""
        ann = image.copy()
        h, w = ann.shape[:2]

        if corners is not None:
            pts = corners.astype(np.int32)
            # Thick green bounding quad
            cv2.polylines(ann, [pts], True, (0, 255, 80), 3)
            # Corner dots + labels
            labels = ["TL", "TR", "BR", "BL"]
            for i, (x, y) in enumerate(pts):
                cx, cy = int(x), int(y)
                cv2.circle(ann, (cx, cy), 16, (0, 0, 0), -1)
                cv2.circle(ann, (cx, cy), 14, (0, 80, 255), -1)
                cv2.circle(ann, (cx, cy), 14, (255, 255, 255), 2)
                cv2.putText(ann, labels[i], (cx + 18, cy - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 80), 2)

            # Draw dimension lines
            tl, tr, br, bl = pts
            # Width line (top edge)
            mid_top = ((tl[0] + tr[0]) // 2, (tl[1] + tr[1]) // 2 - 18)
            cv2.arrowedLine(ann, tuple(tl), tuple(tr), (255, 200, 0), 2, tipLength=0.03)
            cv2.putText(ann, f"{pixel_w}px", mid_top,
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 200, 0), 2)
            # Height line (left edge)
            mid_left = (tl[0] - 60, (tl[1] + bl[1]) // 2)
            cv2.arrowedLine(ann, tuple(tl), tuple(bl), (255, 200, 0), 2, tipLength=0.03)
            cv2.putText(ann, f"{pixel_h}px", mid_left,
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 200, 0), 2)

        # Size badge bottom-right
        badge = f"Detected: {pixel_w} x {pixel_h} px"
        (bw, bh), _ = cv2.getTextSize(badge, cv2.FONT_HERSHEY_SIMPLEX, 0.75, 2)
        bx, by = w - bw - 16, h - 14
        cv2.rectangle(ann, (bx - 8, by - bh - 6), (w - 8, by + 6), (0, 0, 0), -1)
        cv2.putText(ann, badge, (bx, by),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 80), 2)

        return ann

    def _render(self):
        """Scale annotated image to fit the label while keeping aspect ratio."""
        if self._annotated is None:
            return
        lw = self._img_label.width()
        lh = self._img_label.height()
        if lw < 10 or lh < 10:
            return
        rgb = np.ascontiguousarray(cv2.cvtColor(self._annotated, cv2.COLOR_BGR2RGB))
        h, w, ch = rgb.shape
        qimg = QImage(rgb.data, w, h, ch * w, QImage.Format_RGB888)
        qimg._np_ref = rgb
        pixmap = QPixmap.fromImage(qimg).scaled(
            lw, lh, Qt.KeepAspectRatio, Qt.SmoothTransformation)
        self._img_label.setPixmap(pixmap)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._render()

    def keyPressEvent(self, event):
        if event.key() == Qt.Key_Escape:
            self.close()
        super().keyPressEvent(event)


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Projector Calibration - Control Panel")
        self.setMinimumSize(1200, 720)

        self._capture = None
        self._calibration = CalibrationEngine()
        self._processor = ImageProcessor()
        self._detector = DisplayDetector()
        self._projector_win = None
        self._mobile_server = None
        self._last_raw_photo = None

        self._running = False
        self._frozen = False
        self._test_pattern = None
        self._detected_out_w = 0
        self._detected_out_h = 0
        self._out_mode = 0          # 0=fill screen, 1=exact detected, 2=custom %
        self._fps_counter = 0
        self._fps_last_time = time.time()
        self._current_fps = 0.0

        # ESP32-CAM state
        self._esp32: "ESP32CamClient | None" = None
        self._esp32_realtime = False          # live stream on/off
        self._esp32_snapshot: "np.ndarray | None" = None
        self._esp32_distance_cm: float = 0.0
        self._esp32_stream_timer = QTimer(self)
        self._esp32_stream_timer.timeout.connect(self._esp32_stream_tick)

        self._bridge = _Bridge()
        self._bridge.image_received.connect(self._on_mobile_image)

        self._build_ui()
        self._build_shortcuts()
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._pipeline_tick)

    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        root = QHBoxLayout(central)
        root.setSpacing(8)
        root.setContentsMargins(8, 8, 8, 8)

        # ---- Left: previews ----
        left = QVBoxLayout()
        left.setSpacing(6)

        sc_box = QGroupBox("Screen Capture Preview")
        sc_layout = QVBoxLayout(sc_box)
        self._screen_preview = QLabel()
        self._screen_preview.setAlignment(Qt.AlignCenter)
        self._screen_preview.setStyleSheet("background:#111;")
        self._screen_preview.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self._screen_preview.setMinimumSize(480, 270)
        sc_layout.addWidget(self._screen_preview)
        left.addWidget(sc_box)

        mob_box = QGroupBox("Mobile Camera - Detected Display  (drag corners to fine-tune)")
        mob_layout = QVBoxLayout(mob_box)

        # Top bar: title spacer + fullscreen button aligned top-right
        top_bar = QHBoxLayout()
        top_bar.addStretch()
        self._mob_fullscreen_btn = QPushButton("⛶  Full Screen")
        self._mob_fullscreen_btn.setFixedHeight(26)
        self._mob_fullscreen_btn.setStyleSheet(
            "QPushButton {"
            "  background:#1e3a5f; color:#90caf9;"
            "  border:1px solid #1565c0; border-radius:4px;"
            "  padding:2px 10px; font-size:11px; font-weight:bold;"
            "}"
            "QPushButton:hover { background:#1565c0; color:white; }"
        )
        self._mob_fullscreen_btn.setToolTip(
            "Open full-screen viewer showing the image at detected size with bounding box")
        self._mob_fullscreen_btn.clicked.connect(self._open_mob_fullscreen)
        top_bar.addWidget(self._mob_fullscreen_btn)
        mob_layout.addLayout(top_bar)

        self._mobile_preview = CornerPreviewWidget()
        self._mobile_preview.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self._mobile_preview.setMinimumSize(480, 270)
        self._mobile_preview.corners_changed.connect(self._on_corners_dragged)
        mob_layout.addWidget(self._mobile_preview)
        self._detection_info = QLabel("No photo received yet")
        self._detection_info.setStyleSheet("color:#80cbc4;padding:4px;")
        self._detection_info.setWordWrap(True)
        mob_layout.addWidget(self._detection_info)
        left.addWidget(mob_box)

        root.addLayout(left, stretch=3)

        # ---- Right: scrollable controls ----
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setMinimumWidth(310)
        scroll.setMaximumWidth(350)
        ctrl_widget = QWidget()
        controls = QVBoxLayout(ctrl_widget)
        controls.setSpacing(6)
        controls.setContentsMargins(4, 4, 4, 4)
        scroll.setWidget(ctrl_widget)
        root.addWidget(scroll, stretch=1)

        # ======================================================
        # MOBILE CAMERA SERVER GROUP
        # ======================================================
        mob_srv_box = QGroupBox("Mobile Camera")
        mob_srv_box.setStyleSheet(
            "QGroupBox { font-weight:bold; color:#4fc3f7; "
            "border:1px solid #1565c0; border-radius:5px; margin-top:6px; }"
            "QGroupBox::title { subcontrol-origin:margin; left:8px; padding:0 4px; }"
        )
        mob_srv = QVBoxLayout(mob_srv_box)
        mob_srv.setSpacing(6)

        # Start server button — always visible
        self._start_server_btn = QPushButton("Start Mobile Server")
        self._start_server_btn.setStyleSheet(
            "background:#1565c0;color:white;font-weight:bold;"
            "padding:8px;border-radius:4px;font-size:13px;")
        self._start_server_btn.clicked.connect(self._start_mobile_server)
        mob_srv.addWidget(self._start_server_btn)

        # ── Everything below is hidden until server starts ────────────
        self._mob_details = QWidget()
        mob_det = QVBoxLayout(self._mob_details)
        mob_det.setContentsMargins(0, 0, 0, 0)
        mob_det.setSpacing(5)

        mob_det.addWidget(QLabel("Open this URL on your phone browser:"))

        self._url_field = QLineEdit()
        self._url_field.setReadOnly(True)
        self._url_field.setPlaceholderText("http://...")
        self._url_field.setMinimumHeight(36)
        self._url_field.setStyleSheet(
            "QLineEdit {"
            "  background:#0d1b2a; color:#4fc3f7;"
            "  border:2px solid #1976d2; border-radius:5px;"
            "  padding:6px 10px;"
            "  font-family:Consolas,Courier New,monospace;"
            "  font-size:14px; font-weight:bold; letter-spacing:0.5px;"
            "}"
            "QLineEdit:focus { border:2px solid #42a5f5; }"
        )
        mob_det.addWidget(self._url_field)

        self._copy_btn = QPushButton("Copy URL to Clipboard")
        self._copy_btn.setStyleSheet(
            "background:#0d47a1;color:white;padding:6px;"
            "border-radius:4px;font-size:12px;")
        self._copy_btn.clicked.connect(self._copy_url)
        mob_det.addWidget(self._copy_btn)

        mob_det.addWidget(QLabel("Or scan QR code with phone camera:"))
        self._qr_label = QLabel("Generating QR code...")
        self._qr_label.setAlignment(Qt.AlignCenter)
        self._qr_label.setFixedSize(220, 220)
        self._qr_label.setStyleSheet(
            "background:white;border-radius:6px;padding:4px;color:#555;font-size:11px;")
        mob_det.addWidget(self._qr_label, alignment=Qt.AlignHCenter)

        line = QFrame()
        line.setFrameShape(QFrame.HLine)
        line.setStyleSheet("color:#333;")
        mob_det.addWidget(line)

        self._load_photo_btn = QPushButton("Load Photo from File")
        self._load_photo_btn.setStyleSheet("padding:6px;border-radius:4px;")
        self._load_photo_btn.clicked.connect(self._load_photo_file)
        mob_det.addWidget(self._load_photo_btn)

        self._detect_btn = QPushButton("Detect Display Size")
        self._detect_btn.setStyleSheet(
            "background:#6a1b9a;color:white;font-weight:bold;"
            "padding:8px;border-radius:4px;font-size:13px;")
        self._detect_btn.setEnabled(False)
        self._detect_btn.clicked.connect(self._run_detection)
        mob_det.addWidget(self._detect_btn)

        self._reset_detection_btn = QPushButton("Reset Detection")
        self._reset_detection_btn.setStyleSheet(
            "background:#37474f;color:#eceff1;font-weight:bold;"
            "padding:7px;border-radius:4px;font-size:12px;"
            "border:1px solid #546e7a;")
        self._reset_detection_btn.setToolTip(
            "Clear the detected display size and photo.\n"
            "Pipeline reverts to full screen resolution until a new photo is taken.")
        self._reset_detection_btn.clicked.connect(self._reset_detection)
        mob_det.addWidget(self._reset_detection_btn)

        mob_srv.addWidget(self._mob_details)
        self._mob_details.setVisible(False)   # hidden until server starts

        # Stop server button — inside mob_details so only visible when server is running
        self._stop_server_btn = QPushButton("Stop Server")
        self._stop_server_btn.setStyleSheet(
            "background:#b71c1c;color:white;font-weight:bold;"
            "padding:7px;border-radius:4px;font-size:12px;"
            "border:none;")
        self._stop_server_btn.clicked.connect(self._stop_mobile_server)
        mob_det.addWidget(self._stop_server_btn)

        # Prevent the group box from collapsing when details are hidden
        mob_srv_box.setMinimumHeight(70)
        controls.addWidget(mob_srv_box)

        # ======================================================
        # ESP32-CAM GROUP
        # ======================================================
        esp_box = QGroupBox("ESP32-S3 CAM")
        esp_box.setStyleSheet(
            "QGroupBox { font-weight:bold; color:#ff8f00;"
            "border:1px solid #e65100; border-radius:5px; margin-top:6px; }"
            "QGroupBox::title { subcontrol-origin:margin; left:8px; padding:0 4px; }"
        )
        esp = QVBoxLayout(esp_box)
        esp.setSpacing(5)

        # IP + Port — always visible
        ip_row = QHBoxLayout()
        ip_row.addWidget(QLabel("IP:"))
        self._esp_ip_field = QLineEdit("192.168.1.100")
        self._esp_ip_field.setPlaceholderText("ESP32 IP address")
        self._esp_ip_field.setStyleSheet(
            "background:#1a1a1a;color:#ffcc80;border:1px solid #e65100;"
            "border-radius:3px;padding:4px;font-family:monospace;font-size:12px;")
        ip_row.addWidget(self._esp_ip_field)
        port_lbl = QLabel("Port:")
        port_lbl.setFixedWidth(30)
        ip_row.addWidget(port_lbl)
        self._esp_port_field = QLineEdit("80")
        self._esp_port_field.setFixedWidth(48)
        self._esp_port_field.setStyleSheet(
            "background:#1a1a1a;color:#ffcc80;border:1px solid #e65100;"
            "border-radius:3px;padding:4px;font-family:monospace;font-size:12px;")
        ip_row.addWidget(self._esp_port_field)
        esp.addLayout(ip_row)

        # Start Realtime button — always visible, single clear action
        self._esp_start_btn = QPushButton("Start Realtime")
        self._esp_start_btn.setStyleSheet(
            "background:#e65100;color:white;font-weight:bold;"
            "padding:9px;border-radius:5px;font-size:13px;"
            "border:none;")
        self._esp_start_btn.clicked.connect(self._esp32_start_realtime)
        esp.addWidget(self._esp_start_btn)

        # ── Everything below hidden until Start Realtime is clicked ───
        self._esp_details = QWidget()
        esp_det = QVBoxLayout(self._esp_details)
        esp_det.setContentsMargins(0, 0, 0, 0)
        esp_det.setSpacing(5)

        # Stop button — inside details so it only shows when active
        self._esp_stop_btn = QPushButton("Stop Realtime")
        self._esp_stop_btn.setStyleSheet(
            "background:#37474f;color:#eceff1;font-weight:bold;"
            "padding:7px;border-radius:5px;font-size:12px;"
            "border:1px solid #546e7a;")
        self._esp_stop_btn.clicked.connect(self._esp32_stop_realtime)
        esp_det.addWidget(self._esp_stop_btn)

        # Live preview
        self._esp_preview = QLabel("Connecting to ESP32...")
        self._esp_preview.setAlignment(Qt.AlignCenter)
        self._esp_preview.setStyleSheet(
            "background:#0d0d0d;color:#555;border:1px solid #333;"
            "border-radius:4px;font-size:11px;")
        self._esp_preview.setFixedHeight(160)
        esp_det.addWidget(self._esp_preview)

        # Status
        self._esp_status_lbl = QLabel("Starting stream...")
        self._esp_status_lbl.setStyleSheet("color:#ffcc80;font-size:11px;padding:2px;")
        self._esp_status_lbl.setWordWrap(True)
        esp_det.addWidget(self._esp_status_lbl)

        # Distance row
        dist_row = QHBoxLayout()
        dist_row.addWidget(QLabel("Distance:"))
        self._esp_dist_lbl = QLabel("-- cm")
        self._esp_dist_lbl.setStyleSheet(
            "color:#ffcc80;font-weight:bold;font-size:13px;"
            "background:#1a1a1a;padding:3px 8px;border-radius:3px;")
        dist_row.addWidget(self._esp_dist_lbl)
        self._esp_read_dist_btn = QPushButton("Read")
        self._esp_read_dist_btn.setStyleSheet(
            "background:#e65100;color:white;padding:4px 8px;border-radius:3px;")
        self._esp_read_dist_btn.clicked.connect(self._esp32_read_distance)
        dist_row.addWidget(self._esp_read_dist_btn)
        esp_det.addLayout(dist_row)

        # Manual distance
        manual_row = QHBoxLayout()
        manual_row.addWidget(QLabel("Manual dist (cm):"))
        self._esp_manual_dist = QLineEdit("0")
        self._esp_manual_dist.setFixedWidth(60)
        self._esp_manual_dist.setStyleSheet(
            "background:#1a1a1a;color:#ffcc80;border:1px solid #555;"
            "border-radius:3px;padding:3px;font-family:monospace;")
        manual_row.addWidget(self._esp_manual_dist)
        esp_det.addLayout(manual_row)

        # Take Picture + Analyze
        btn_row = QHBoxLayout()
        self._esp_snapshot_btn = QPushButton("Take Picture")
        self._esp_snapshot_btn.setStyleSheet(
            "background:#1565c0;color:white;font-weight:bold;"
            "padding:7px;border-radius:4px;font-size:12px;")
        self._esp_snapshot_btn.clicked.connect(self._esp32_take_snapshot)
        btn_row.addWidget(self._esp_snapshot_btn)

        self._esp_analyze_btn = QPushButton("Analyze")
        self._esp_analyze_btn.setStyleSheet(
            "background:#6a1b9a;color:white;font-weight:bold;"
            "padding:7px;border-radius:4px;font-size:12px;")
        self._esp_analyze_btn.setEnabled(False)
        self._esp_analyze_btn.clicked.connect(self._esp32_analyze)
        btn_row.addWidget(self._esp_analyze_btn)
        esp_det.addLayout(btn_row)

        esp.addWidget(self._esp_details)
        self._esp_details.setVisible(False)   # hidden until Start Realtime clicked

        esp_box.setMinimumHeight(100)
        controls.addWidget(esp_box)

        # ---- Source ----
        src_box = QGroupBox("Source")
        src = QVBoxLayout(src_box)
        src.addWidget(QLabel("Capture Monitor:"))
        self._monitor_combo = QComboBox()
        self._populate_monitors()
        src.addWidget(self._monitor_combo)
        src.addWidget(QLabel("Projector Screen (extended):"))
        self._output_screen_combo = QComboBox()
        self._populate_output_screens()
        src.addWidget(self._output_screen_combo)
        controls.addWidget(src_box)

        # ---- Pipeline ----
        pipe_box = QGroupBox("Pipeline")
        pipe = QVBoxLayout(pipe_box)
        self._start_btn = QPushButton("Start  [Space]")
        self._start_btn.setStyleSheet(
            "background:#2e7d32;color:white;font-weight:bold;padding:7px;border-radius:4px;")
        self._start_btn.clicked.connect(self._start_pipeline)
        pipe.addWidget(self._start_btn)
        self._stop_btn = QPushButton("Stop")
        self._stop_btn.setStyleSheet(
            "background:#c62828;color:white;font-weight:bold;padding:7px;border-radius:4px;")
        self._stop_btn.setEnabled(False)
        self._stop_btn.clicked.connect(self._stop_pipeline)
        pipe.addWidget(self._stop_btn)
        self._freeze_btn = QPushButton("Freeze  [F]")
        self._freeze_btn.setCheckable(True)
        self._freeze_btn.setStyleSheet("padding:6px;border-radius:4px;")
        self._freeze_btn.clicked.connect(self._toggle_freeze)
        pipe.addWidget(self._freeze_btn)
        self._fps_label = QLabel("FPS: --")
        pipe.addWidget(self._fps_label)
        self._pipeline_status = QLabel("Idle")
        self._pipeline_status.setStyleSheet("color:gray;")
        pipe.addWidget(self._pipeline_status)
        controls.addWidget(pipe_box)

        # ---- Output Size Mode ----
        out_box = QGroupBox("Output Size")
        out_box.setStyleSheet(
            "QGroupBox { font-weight:bold; color:#80cbc4;"
            "border:1px solid #00695c; border-radius:5px; margin-top:6px; }"
            "QGroupBox::title { subcontrol-origin:margin; left:8px; padding:0 4px; }"
        )
        out_lay = QVBoxLayout(out_box)
        out_lay.setSpacing(5)

        self._out_mode_combo = QComboBox()
        self._out_mode_combo.addItems([
            "Fill Screen  (scale up to fit)",
            "Exact Detected Size",
            "Custom Scale %",
        ])
        self._out_mode_combo.setStyleSheet("padding:4px;")
        self._out_mode_combo.currentIndexChanged.connect(self._on_out_mode_changed)
        out_lay.addWidget(self._out_mode_combo)

        # Custom scale row — only visible in Custom mode
        self._custom_scale_row = QWidget()
        cs_row = QHBoxLayout(self._custom_scale_row)
        cs_row.setContentsMargins(0, 0, 0, 0)
        cs_row.addWidget(QLabel("Scale:"))
        from PyQt5.QtWidgets import QSpinBox as _QSpinBox
        self._custom_scale_spin = _QSpinBox()
        self._custom_scale_spin.setRange(10, 400)
        self._custom_scale_spin.setValue(100)
        self._custom_scale_spin.setSuffix(" %")
        self._custom_scale_spin.setStyleSheet("padding:3px;")
        cs_row.addWidget(self._custom_scale_spin)
        out_lay.addWidget(self._custom_scale_row)
        self._custom_scale_row.setVisible(False)

        self._out_size_lbl = QLabel("Output: full screen resolution")
        self._out_size_lbl.setStyleSheet("color:#80cbc4;font-size:11px;")
        self._out_size_lbl.setWordWrap(True)
        out_lay.addWidget(self._out_size_lbl)
        controls.addWidget(out_box)

        # ---- Test Patterns ----
        tp_box = QGroupBox("Test Pattern")
        tp = QVBoxLayout(tp_box)
        self._pattern_combo = QComboBox()
        self._pattern_combo.addItems(
            ["Live Screen Cast", "Grid", "Crosshair", "Color Bars", "White", "Black"])
        self._pattern_combo.currentIndexChanged.connect(self._on_pattern_changed)
        tp.addWidget(self._pattern_combo)
        controls.addWidget(tp_box)

        # ---- Calibration ----
        cal_box = QGroupBox("Calibration")
        cal = QVBoxLayout(cal_box)
        btn_reset = QPushButton("Reset  [R]")
        btn_reset.clicked.connect(self._reset_calibration)
        cal.addWidget(btn_reset)
        row = QHBoxLayout()
        btn_save = QPushButton("Save Cal")
        btn_save.clicked.connect(self._save_calibration)
        row.addWidget(btn_save)
        btn_load = QPushButton("Load Cal")
        btn_load.clicked.connect(self._load_calibration)
        row.addWidget(btn_load)
        cal.addLayout(row)
        self._cal_status_lbl = QLabel("Status: Not calibrated")
        self._cal_status_lbl.setStyleSheet("color:orange;")
        self._cal_status_lbl.setWordWrap(True)
        cal.addWidget(self._cal_status_lbl)
        controls.addWidget(cal_box)

        # ---- Image Adjustments ----
        adj_box = QGroupBox("Image Adjustments")
        adj = QVBoxLayout(adj_box)
        self._brightness_slider = self._add_slider(
            adj, "Brightness", -100, 100, 0,
            lambda v: setattr(self._processor, "brightness", v))
        self._contrast_slider = self._add_slider(
            adj, "Contrast", 50, 200, 100,
            lambda v: setattr(self._processor, "contrast", v / 100.0))
        self._gamma_slider = self._add_slider(
            adj, "Gamma", 30, 300, 100,
            lambda v: self._processor.set_gamma(v / 100.0))
        self._temp_slider = self._add_slider(
            adj, "Color Temp", -100, 100, 0,
            lambda v: setattr(self._processor, "color_temp", v))
        btn_ra = QPushButton("Reset Adjustments")
        btn_ra.clicked.connect(self._reset_adjustments)
        adj.addWidget(btn_ra)
        controls.addWidget(adj_box)

        # ---- Zoom / Pan ----
        zp_box = QGroupBox("Zoom / Pan")
        zp = QVBoxLayout(zp_box)
        self._zoom_slider = self._add_slider(
            zp, "Zoom", 100, 300, 100,
            lambda v: setattr(self._processor, "zoom", v / 100.0))
        self._pan_x_slider = self._add_slider(
            zp, "Pan X", -500, 500, 0,
            lambda v: setattr(self._processor, "pan_x", v))
        self._pan_y_slider = self._add_slider(
            zp, "Pan Y", -500, 500, 0,
            lambda v: setattr(self._processor, "pan_y", v))
        btn_rzp = QPushButton("Reset Zoom/Pan")
        btn_rzp.clicked.connect(self._reset_zoom_pan)
        zp.addWidget(btn_rzp)
        controls.addWidget(zp_box)

        controls.addStretch()

    def _add_slider(self, layout, label, lo, hi, default, callback):
        layout.addWidget(QLabel(f"{label}:"))
        s = QSlider(Qt.Horizontal)
        s.setRange(lo, hi)
        s.setValue(default)
        s.valueChanged.connect(callback)
        layout.addWidget(s)
        return s

    def _build_shortcuts(self):
        QShortcut(QKeySequence("Space"),  self, self._start_pipeline)
        QShortcut(QKeySequence("F"),      self, self._toggle_freeze)
        QShortcut(QKeySequence("R"),      self, self._reset_calibration)
        QShortcut(QKeySequence("Escape"), self, self._stop_pipeline)

    # ==================================================================
    # MONITORS
    # ==================================================================
    def _populate_monitors(self):
        self._monitor_combo.clear()
        try:
            import mss
            with mss.mss() as sct:
                for i, m in enumerate(sct.monitors[1:], start=1):
                    self._monitor_combo.addItem(
                        f"Monitor {i}  ({m['width']}x{m['height']})", i)
        except Exception:
            self._monitor_combo.addItem("Monitor 1", 1)

    def _populate_output_screens(self):
        self._output_screen_combo.clear()
        for i, s in enumerate(QApplication.screens()):
            g = s.geometry()
            tag = "[Primary]" if i == 0 else "[Extended]"
            self._output_screen_combo.addItem(
                f"Screen {i}  ({g.width()}x{g.height()})  {tag}", i)
        if self._output_screen_combo.count() > 1:
            self._output_screen_combo.setCurrentIndex(1)

    # ==================================================================
    # MOBILE SERVER
    # ==================================================================
    def _start_mobile_server(self):
        if self._mobile_server:
            return
        self._mobile_server = MobileCamServer(
            on_image_received=lambda img: self._bridge.image_received.emit(img),
            port=5050)
        self._mobile_server.start()
        ip, port = self._mobile_server.get_address()
        url = f"http://{ip}:{port}"

        self._url_field.setText(url)
        self._url_field.setCursorPosition(0)
        self._show_qr(url)

        self._start_server_btn.setEnabled(False)
        self._start_server_btn.setText("Server Running")
        self._start_server_btn.setStyleSheet(
            "background:#1b5e20;color:white;font-weight:bold;"
            "padding:8px;border-radius:4px;font-size:13px;")

        # Reveal all mobile camera features now that server is running
        self._mob_details.setVisible(True)

    def _stop_mobile_server(self):
        """Stop the mobile server and reset the mobile camera section."""
        if self._mobile_server:
            self._mobile_server.stop()
            self._mobile_server = None

        # Hide all features and reset the start button
        self._mob_details.setVisible(False)
        self._url_field.clear()
        self._qr_label.clear()
        self._qr_label.setText("QR code appears here\nafter starting server")
        self._start_server_btn.setEnabled(True)
        self._start_server_btn.setText("Start Mobile Server")
        self._start_server_btn.setStyleSheet(
            "background:#1565c0;color:white;font-weight:bold;"
            "padding:8px;border-radius:4px;font-size:13px;")

    def _show_qr(self, url: str):
        qr = qrcode.QRCode(
            version=1,
            error_correction=qrcode.constants.ERROR_CORRECT_M,
            box_size=5,
            border=2,
        )
        qr.add_data(url)
        qr.make(fit=True)
        pil_img = qr.make_image(fill_color="black", back_color="white").convert("RGB")
        buf = io.BytesIO()
        pil_img.save(buf, format="PNG")
        buf.seek(0)
        qimg = QImage()
        qimg.loadFromData(buf.read())
        pixmap = QPixmap.fromImage(qimg).scaled(
            210, 210, Qt.KeepAspectRatio, Qt.SmoothTransformation)
        self._qr_label.setPixmap(pixmap)
        self._qr_label.setText("")

    def _copy_url(self):
        url = self._url_field.text()
        if not url:
            return
        QApplication.clipboard().setText(url)
        # Flash green to confirm
        self._url_field.setStyleSheet(
            "QLineEdit {"
            "  background:#0d2b0d;color:#69f0ae;"
            "  border:2px solid #2e7d32;border-radius:5px;"
            "  padding:6px 10px;"
            "  font-family:Consolas,Courier New,monospace;"
            "  font-size:14px;font-weight:bold;"
            "}"
        )
        self._copy_btn.setText("Copied!")
        QTimer.singleShot(1500, self._reset_url_style)

    def _reset_url_style(self):
        self._url_field.setStyleSheet(
            "QLineEdit {"
            "  background:#0d1b2a;color:#4fc3f7;"
            "  border:2px solid #1976d2;border-radius:5px;"
            "  padding:6px 10px;"
            "  font-family:Consolas,Courier New,monospace;"
            "  font-size:14px;font-weight:bold;"
            "}"
        )
        self._copy_btn.setText("Copy URL to Clipboard")

    def _on_mobile_image(self, img: np.ndarray):
        self._last_raw_photo = img
        self._detect_btn.setEnabled(True)
        self._detection_info.setText(
            f"Photo received  {img.shape[1]}x{img.shape[0]}px  - click Detect Display Size")
        self._mobile_preview.set_frame(img, None)

    def _open_mob_fullscreen(self):
        """Open the fullscreen viewer for the current detected image."""
        if self._last_raw_photo is None:
            QMessageBox.information(
                self, "Full Screen View",
                "No photo yet.\nTake a photo or load one first, then detect.")
            return

        # Use annotated image if detection has run, else raw photo
        display_img = (self._detector.last_annotated
                       if self._detector.last_annotated is not None
                       else self._last_raw_photo)

        corners   = self._detector.last_corners
        pixel_w   = self._detector.last_pixel_w
        pixel_h   = self._detector.last_pixel_h
        aspect    = self._detector.last_aspect
        confidence = self._detector.last_confidence

        # If detection hasn't run yet, show raw photo with no bounding box
        if pixel_w == 0:
            pixel_w = display_img.shape[1]
            pixel_h = display_img.shape[0]
            aspect  = pixel_w / pixel_h if pixel_h > 0 else 1.0

        viewer = _FullscreenViewer(
            display_img, corners, pixel_w, pixel_h, aspect, confidence, parent=self)
        viewer.show()

    def _load_photo_file(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Load Photo", "", "Images (*.jpg *.jpeg *.png *.bmp)")
        if path:
            img = cv2.imread(path)
            if img is not None:
                self._on_mobile_image(img)
            else:
                QMessageBox.warning(self, "Load Photo", "Could not read image.")

    def _run_detection(self):
        if self._last_raw_photo is None:
            return
        result = self._detector.detect(self._last_raw_photo)
        self._mobile_preview.set_frame(result["annotated"], result["corners"])

        # Build info string including geometry/distance data
        msg = result["message"]
        geo = result.get("geometry")
        if geo:
            msg += (
                f"\n\nDistance to wall: ~{geo['distance_m']} m"
                f"\nPhysical size: {geo['display_width_m']} m x {geo['display_height_m']} m"
                f"\nAlgorithms: {geo['vote_map']}"
            )
        self._detection_info.setText(msg)

        if result["success"]:
            if self._capture:
                sw, sh = self._capture.get_resolution()
            else:
                g = QApplication.screens()[0].geometry()
                sw, sh = g.width(), g.height()
            self._detected_out_w, self._detected_out_h = \
                self._detector.compute_output_size(sw, sh)
            self._calibration.compute_homography(
                result["corners"], self._detected_out_w, self._detected_out_h)
            conf_pct = int(result.get("confidence", 0) * 100)
            self._set_cal_status(
                f"Calibrated  {result['pixel_w']}x{result['pixel_h']}px  "
                f"aspect {result['aspect_ratio']:.4f}  "
                f"output {self._detected_out_w}x{self._detected_out_h}  "
                f"conf {conf_pct}%",
                "#2e7d32" if conf_pct >= 70 else "#ff9800")
            self._update_out_size_label()
        else:
            self._set_cal_status("Detection failed - retake photo", "red")

    # ==================================================================
    # PIPELINE
    # ==================================================================
    def _start_pipeline(self):
        if self._running:
            return
        try:
            mon_idx = self._monitor_combo.currentData() or 1
            self._capture = ScreenCapture(monitor_index=mon_idx)
        except Exception as e:
            QMessageBox.critical(self, "Capture Error", str(e))
            return
        out_idx = self._output_screen_combo.currentData() or 1
        self._projector_win = ProjectorWindow(parent=self, screen_index=out_idx)
        self._projector_win.closed_by_user.connect(self._stop_pipeline)
        self._running = True
        self._frozen = False
        self._freeze_btn.setChecked(False)
        self._start_btn.setEnabled(False)
        self._stop_btn.setEnabled(True)
        self._set_status("Running", "#2e7d32")
        QTimer.singleShot(200, lambda: self._timer.start(33))

    def _stop_pipeline(self):
        self._timer.stop()
        self._running = False
        if self._projector_win:
            self._projector_win.set_black()
            self._projector_win.close()
            self._projector_win = None
        if self._capture:
            self._capture.release()
            self._capture = None
        self._start_btn.setEnabled(True)
        self._stop_btn.setEnabled(False)
        self._freeze_btn.setChecked(False)
        self._fps_label.setText("FPS: --")
        self._set_status("Idle", "gray")

    def _pipeline_tick(self):
        if not self._capture:
            return
        try:
            screen_frame = self._capture.capture()
        except Exception as e:
            self._set_status(f"Capture error: {e}", "red")
            return

        screen_w, screen_h = self._capture.get_resolution()

        # Resolve output dimensions based on selected mode
        out_w, out_h = self._resolve_output_size(screen_w, screen_h)

        if self._test_pattern:
            frame = self._processor.generate_test_pattern(out_w, out_h, self._test_pattern)
            if self._projector_win:
                self._projector_win.force_frame(frame)
        else:
            # Resize screen cast to resolved output dimensions (high quality)
            resized = cv2.resize(screen_frame, (out_w, out_h),
                                 interpolation=cv2.INTER_LANCZOS4)
            processed = self._processor.adjust(resized)
            corrected = self._calibration.apply_correction(processed, out_w, out_h)
            if self._projector_win:
                self._projector_win.update_frame(corrected)

        self._update_label_preview(self._screen_preview, screen_frame)

        self._fps_counter += 1
        now = time.time()
        elapsed = now - self._fps_last_time
        if elapsed >= 1.0:
            self._current_fps = self._fps_counter / elapsed
            self._fps_label.setText(f"FPS: {self._current_fps:.1f}")
            self._fps_counter = 0
            self._fps_last_time = now
            # Refresh output size label once per second
            self._update_out_size_label()

    def _update_label_preview(self, label, bgr_frame):
        try:
            rgb = np.ascontiguousarray(cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB))
            h, w, ch = rgb.shape
            qimg = QImage(rgb.data, w, h, ch * w, QImage.Format_RGB888)
            qimg._np_ref = rgb
            pixmap = QPixmap.fromImage(qimg).scaled(
                label.width(), label.height(),
                Qt.KeepAspectRatio, Qt.SmoothTransformation)
            label.setPixmap(pixmap)
        except Exception:
            pass

    # ==================================================================
    # CALIBRATION
    # ==================================================================
    def _on_corners_dragged(self, corners):
        out_w = self._detected_out_w or (self._capture.get_resolution()[0] if self._capture else 1920)
        out_h = self._detected_out_h or (self._capture.get_resolution()[1] if self._capture else 1080)
        self._calibration.set_corners_manual(corners, out_w, out_h)
        self._set_cal_status("Calibrated (manual)", "#2e7d32")

    def _reset_calibration(self):
        self._calibration.reset()
        self._detected_out_w = 0
        self._detected_out_h = 0
        self._set_cal_status("Not calibrated", "orange")

    def _reset_detection(self):
        """
        Reset everything back to the state before a photo was given.
        - Clears the photo and detection result
        - Resets detected output dimensions (pipeline uses full screen res again)
        - Resets calibration homography
        - Clears the mobile preview panel
        - Disables the Detect button until a new photo arrives
        """
        self._last_raw_photo = None
        self._detected_out_w = 0
        self._detected_out_h = 0
        self._calibration.reset()
        self._detector.last_corners = None
        self._detector.last_pixel_w = 0
        self._detector.last_pixel_h = 0
        self._detector.last_aspect  = 0.0
        self._detector.last_confidence = 0.0
        self._detector.last_dewarped = None
        self._detector.last_geometry = None

        # Clear the preview panel
        import numpy as np
        blank = np.zeros((270, 480, 3), dtype=np.uint8)
        cv2.putText(blank, "No photo — take a new one",
                    (30, 140), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (100, 100, 100), 2)
        self._mobile_preview.set_frame(blank, None)

        self._detection_info.setText("Detection reset — take a new photo")
        self._detect_btn.setEnabled(False)
        self._set_cal_status("Not calibrated", "orange")

    # ==================================================================
    # ESP32-CAM
    # ==================================================================
    def _get_esp32(self) -> "ESP32CamClient":
        """Get or create ESP32 client with current IP/port settings."""
        ip   = self._esp_ip_field.text().strip() or "192.168.1.100"
        port = int(self._esp_port_field.text().strip() or "80")
        if (self._esp32 is None or
                self._esp32.ip != ip or self._esp32.port != port):
            if self._esp32:
                self._esp32.stop_stream()
            self._esp32 = ESP32CamClient(ip=ip, port=port)
        return self._esp32

    def _esp32_start_realtime(self):
        """Start the ESP32 MJPEG stream and reveal all features."""
        esp = self._get_esp32()
        esp.start_stream()
        self._esp32_realtime = True

        # Update start button to show active state
        self._esp_start_btn.setText("Realtime  ON")
        self._esp_start_btn.setStyleSheet(
            "background:#2e7d32;color:white;font-weight:bold;"
            "padding:9px;border-radius:5px;font-size:13px;border:none;")
        self._esp_start_btn.setEnabled(False)   # disable until stopped

        # Reveal all features
        self._esp_details.setVisible(True)
        self._esp_status_lbl.setText(f"Connecting to {esp.ip}:{esp.port}...")
        self._esp_status_lbl.setStyleSheet("color:#ffcc80;font-size:11px;")

        # Start UI refresh timer
        self._esp32_stream_timer.start(66)   # ~15 fps

    def _esp32_stop_realtime(self):
        """Stop the ESP32 stream and hide all features."""
        self._esp32_realtime = False
        self._esp32_stream_timer.stop()

        if self._esp32:
            self._esp32.stop_stream()

        # Hide all features
        self._esp_details.setVisible(False)

        # Reset start button
        self._esp_start_btn.setText("Start Realtime")
        self._esp_start_btn.setStyleSheet(
            "background:#e65100;color:white;font-weight:bold;"
            "padding:9px;border-radius:5px;font-size:13px;border:none;")
        self._esp_start_btn.setEnabled(True)

    def _esp32_stream_tick(self):
        """Called every 66ms to pull latest frame from ESP32 and show it."""
        if not self._esp32:
            return
        frame = self._esp32.get_latest_frame()
        if frame is not None:
            self._update_esp_preview(frame)
            fps = self._esp32.get_fps()
            self._esp_status_lbl.setText(
                f"Connected  {self._esp32.ip}  {fps:.1f} fps")
            self._esp_status_lbl.setStyleSheet(
                "color:#69f0ae;font-size:11px;font-weight:bold;")
        else:
            err = self._esp32.get_error()
            if err:
                self._esp_status_lbl.setText(err)
                self._esp_status_lbl.setStyleSheet("color:#ff5252;font-size:11px;")

    def _esp32_take_snapshot(self):
        """Capture a single frame from ESP32 /capture endpoint."""
        esp = self._get_esp32()
        self._esp_status_lbl.setText("Capturing snapshot...")
        self._esp_status_lbl.setStyleSheet("color:#ffcc80;font-size:11px;")
        QApplication.processEvents()

        # If realtime is on, grab the latest live frame instead of HTTP request
        if self._esp32_realtime and esp.get_latest_frame() is not None:
            frame = esp.get_latest_frame()
        else:
            frame = esp.capture_snapshot()

        if frame is None:
            self._esp_status_lbl.setText(
                f"Snapshot failed: {esp.get_error()}")
            self._esp_status_lbl.setStyleSheet("color:#ff5252;font-size:11px;")
            return

        self._esp32_snapshot = frame
        self._last_raw_photo = frame          # feed into main detection pipeline
        self._update_esp_preview(frame)
        self._mobile_preview.set_frame(frame, None)
        self._detection_info.setText(
            f"ESP32 snapshot: {frame.shape[1]}x{frame.shape[0]}px  "
            f"— click Analyze or Detect Display Size")
        self._detect_btn.setEnabled(True)
        self._esp_analyze_btn.setEnabled(True)
        self._esp_status_lbl.setText(
            f"Snapshot OK  {frame.shape[1]}x{frame.shape[0]}px")
        self._esp_status_lbl.setStyleSheet("color:#69f0ae;font-size:11px;")

    def _esp32_read_distance(self):
        """Read distance from ESP32 ultrasonic sensor."""
        esp = self._get_esp32()
        dist = esp.get_distance_cm()
        if dist > 0:
            self._esp32_distance_cm = dist
            self._esp_dist_lbl.setText(f"{dist:.1f} cm")
            # Update detector's known display width using distance
            # Assume standard 16:9 projector: width ≈ distance * tan(FOV/2) * 2
            # We store it for the geometry analyzer
            self._detector.set_known_display_width(dist / 100.0 * 0.9)
        else:
            self._esp_dist_lbl.setText("-- cm  (no sensor)")

    def _esp32_analyze(self):
        """
        Full analysis pipeline on the ESP32 snapshot:
          1. Read distance from ESP32 (or manual input)
          2. Run display detection with HSV white mask + edge detection
          3. Apply perspective correction
          4. Compute real-world dimensions using pixel-to-distance scaling
          5. Update calibration and output size
        """
        if self._esp32_snapshot is None and self._last_raw_photo is None:
            QMessageBox.warning(self, "Analyze", "Take a picture first.")
            return

        img = self._esp32_snapshot if self._esp32_snapshot is not None \
              else self._last_raw_photo

        # Get distance — prefer ESP32 sensor, fall back to manual input
        dist_cm = 0.0
        try:
            dist_cm = float(self._esp_manual_dist.text().strip() or "0")
        except ValueError:
            pass
        if dist_cm <= 0 and self._esp32:
            dist_cm = self._esp32.get_distance_cm()
        if dist_cm > 0:
            self._esp32_distance_cm = dist_cm
            self._esp_dist_lbl.setText(f"{dist_cm:.1f} cm")
            # Pass known distance to detector for accurate real-world sizing
            self._detector.set_known_display_width(dist_cm / 100.0 * 0.9)

        # Run full detection
        result = self._detector.detect(img)
        self._mobile_preview.set_frame(result["annotated"], result["corners"])

        geo = result.get("geometry") or {}
        dist_m = dist_cm / 100.0 if dist_cm > 0 else geo.get("distance_m", 0)

        # Pixel-to-distance scaling
        ppm = 0.0
        real_w_m = geo.get("display_width_m", 0)
        if result["success"] and real_w_m > 0:
            ppm = result["pixel_w"] / real_w_m

        msg = result["message"]
        if dist_cm > 0:
            msg += f"\n\nESP32 distance: {dist_cm:.1f} cm ({dist_m:.2f} m)"
        if ppm > 0:
            msg += f"\nPixels/metre: {ppm:.1f}"
        if real_w_m > 0:
            msg += (f"\nReal size: {geo['display_width_m']}m x "
                    f"{geo['display_height_m']}m")
        self._detection_info.setText(msg)

        if result["success"]:
            if self._capture:
                sw, sh = self._capture.get_resolution()
            else:
                g = QApplication.screens()[0].geometry()
                sw, sh = g.width(), g.height()
            self._detected_out_w, self._detected_out_h = \
                self._detector.compute_output_size(sw, sh)
            self._calibration.compute_homography(
                result["corners"], self._detected_out_w, self._detected_out_h)
            conf_pct = int(result.get("confidence", 0) * 100)
            self._set_cal_status(
                f"Analyzed  {result['pixel_w']}x{result['pixel_h']}px  "
                f"aspect {result['aspect_ratio']:.4f}  "
                f"output {self._detected_out_w}x{self._detected_out_h}  "
                f"conf {conf_pct}%  dist {dist_cm:.0f}cm",
                "#2e7d32" if conf_pct >= 70 else "#ff9800")
        else:
            self._set_cal_status("Analysis failed — retake photo", "red")

    def _update_esp_preview(self, bgr_frame: np.ndarray):
        """Show a frame in the ESP32 preview label."""
        try:
            rgb = np.ascontiguousarray(
                cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB))
            h, w, ch = rgb.shape
            qimg = QImage(rgb.data, w, h, ch * w, QImage.Format_RGB888)
            qimg._np_ref = rgb
            pixmap = QPixmap.fromImage(qimg).scaled(
                self._esp_preview.width(),
                self._esp_preview.height(),
                Qt.KeepAspectRatio,
                Qt.SmoothTransformation)
            self._esp_preview.setPixmap(pixmap)
        except Exception:
            pass

    def _save_calibration(self):
        if not self._calibration.has_calibration():
            QMessageBox.warning(self, "Save", "Nothing to save.")
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Save Calibration", "calibration.npz", "NumPy (*.npz)")
        if path:
            try:
                self._calibration.save(path)
                self._set_cal_status(f"Saved: {path}", "#2e7d32")
            except Exception as e:
                QMessageBox.critical(self, "Save Error", str(e))

    def _load_calibration(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Load Calibration", "", "NumPy (*.npz)")
        if path:
            try:
                self._calibration.load(path)
                self._set_cal_status(f"Loaded: {path}", "#2e7d32")
            except Exception as e:
                QMessageBox.critical(self, "Load Error", str(e))

    # ==================================================================
    # CONTROLS
    # ==================================================================
    def _toggle_freeze(self):
        self._frozen = not self._frozen
        self._freeze_btn.setChecked(self._frozen)
        if self._projector_win:
            self._projector_win.set_frozen(self._frozen)
        self._set_status(
            "Frozen" if self._frozen else "Running",
            "#1565c0" if self._frozen else "#2e7d32")

    def _on_pattern_changed(self, idx):
        patterns = [None, "grid", "crosshair", "colorbars", "white", "black"]
        self._test_pattern = patterns[idx]

    def _on_out_mode_changed(self, idx: int):
        self._out_mode = idx
        self._custom_scale_row.setVisible(idx == 2)
        self._update_out_size_label()

    def _update_out_size_label(self):
        """Refresh the output size info label based on current mode."""
        if not self._capture:
            sw, sh = QApplication.screens()[0].geometry().width(), \
                     QApplication.screens()[0].geometry().height()
        else:
            sw, sh = self._capture.get_resolution()
        ow, oh = self._resolve_output_size(sw, sh)
        self._out_size_lbl.setText(f"Output: {ow} × {oh} px")

    def _resolve_output_size(self, screen_w: int, screen_h: int) -> tuple:
        """
        Compute the actual output dimensions to use for the cast frame.

        Mode 0 — Fill Screen:
            Scale the detected aspect ratio UP to fill the projector screen.
            The cast fills the entire screen; homography corrects geometry.

        Mode 1 — Exact Detected Size:
            Use the pixel dimensions measured from the photo directly.
            Smaller than screen if the projection doesn't fill the camera frame.

        Mode 2 — Custom Scale %:
            Apply a percentage scale to the detected size.
            100% = exact, 150% = 1.5× upscale, 200% = double, etc.
        """
        has_detection = self._detected_out_w > 0 and self._detected_out_h > 0

        if not has_detection:
            # No calibration yet — always use full screen
            return screen_w, screen_h

        det_w = self._detected_out_w
        det_h = self._detected_out_h
        aspect = det_w / det_h if det_h > 0 else screen_w / screen_h

        if self._out_mode == 0:
            # Fill screen — scale detected aspect to maximum that fits screen
            if screen_w / screen_h > aspect:
                oh = screen_h
                ow = int(round(oh * aspect))
            else:
                ow = screen_w
                oh = int(round(ow / aspect))
            # Ensure even
            ow = ow - (ow % 2)
            oh = oh - (oh % 2)
            return max(ow, 2), max(oh, 2)

        elif self._out_mode == 1:
            # Exact detected size — use as-is
            return det_w, det_h

        else:
            # Custom scale %
            pct = self._custom_scale_spin.value() / 100.0
            ow = int(round(det_w * pct))
            oh = int(round(det_h * pct))
            # Clamp to screen bounds
            if ow > screen_w or oh > screen_h:
                scale = min(screen_w / ow, screen_h / oh)
                ow = int(ow * scale)
                oh = int(oh * scale)
            ow = max(ow - (ow % 2), 2)
            oh = max(oh - (oh % 2), 2)
            return ow, oh

    def _reset_adjustments(self):
        self._brightness_slider.setValue(0)
        self._contrast_slider.setValue(100)
        self._gamma_slider.setValue(100)
        self._temp_slider.setValue(0)

    def _reset_zoom_pan(self):
        self._zoom_slider.setValue(100)
        self._pan_x_slider.setValue(0)
        self._pan_y_slider.setValue(0)

    def _set_status(self, msg, color):
        self._pipeline_status.setText(msg)
        self._pipeline_status.setStyleSheet(f"color:{color};")

    def _set_cal_status(self, msg, color):
        self._cal_status_lbl.setText(f"Status: {msg}")
        self._cal_status_lbl.setStyleSheet(f"color:{color};")

    def closeEvent(self, event):
        self._stop_pipeline()
        if self._mobile_server:
            self._mobile_server.stop()
        if self._esp32:
            self._esp32.stop_stream()
        self._esp32_stream_timer.stop()
        super().closeEvent(event)

    def moveEvent(self, event):
        primary = QApplication.screens()[0]
        geo = primary.availableGeometry()
        pos = self.pos()
        sx = max(geo.x(), min(pos.x(), geo.x() + geo.width() - self.width()))
        sy = max(geo.y(), min(pos.y(), geo.y() + geo.height() - self.height()))
        if sx != pos.x() or sy != pos.y():
            self.move(sx, sy)
        super().moveEvent(event)
