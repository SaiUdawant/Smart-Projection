"""
ESP32-S3 CAM Client
====================
Connects to an ESP32-CAM streaming over HTTP.

Supported stream formats:
  - MJPEG stream  : http://<ip>/stream  (continuous JPEG frames)
  - Single capture: http://<ip>/capture (one JPEG per request)
  - Distance API  : http://<ip>/distance (JSON: {"distance_cm": 120})

The ESP32CamClient runs a background thread that continuously pulls
frames from the MJPEG stream and stores the latest one.
The Qt UI reads frames via get_latest_frame() without blocking.

Typical ESP32-CAM Arduino sketch endpoints:
  /stream   -> MJPEG multipart stream
  /capture  -> single JPEG snapshot
  /distance -> JSON distance from ultrasonic sensor (optional)
"""
from __future__ import annotations
import threading
import time
import urllib.request
import urllib.error
import json
import numpy as np
import cv2
from typing import Callable


class ESP32CamClient:
    # Default endpoints — user can override
    STREAM_PATH   = "/stream"
    CAPTURE_PATH  = "/capture"
    DISTANCE_PATH = "/distance"

    def __init__(self, ip: str = "192.168.1.100", port: int = 80):
        self.ip   = ip.strip()
        self.port = port
        self._base_url = f"http://{self.ip}:{self.port}"

        self._latest_frame: "np.ndarray | None" = None
        self._latest_distance_cm: float = 0.0
        self._running  = False
        self._thread: "threading.Thread | None" = None
        self._lock = threading.Lock()

        self._frame_count  = 0
        self._fps          = 0.0
        self._fps_time     = time.time()
        self._connected    = False
        self._error_msg    = ""

        # Optional callback fired on every new frame
        self.on_frame: "Callable[[np.ndarray], None] | None" = None

    # ------------------------------------------------------------------
    # Connection management
    # ------------------------------------------------------------------
    def start_stream(self):
        """Start background MJPEG stream thread."""
        if self._running:
            return
        self._running = True
        self._connected = False
        self._error_msg = ""
        self._thread = threading.Thread(
            target=self._stream_loop, daemon=True)
        self._thread.start()

    def stop_stream(self):
        """Stop the background stream thread."""
        self._running = False
        self._connected = False

    def is_connected(self) -> bool:
        return self._connected

    def get_error(self) -> str:
        return self._error_msg

    # ------------------------------------------------------------------
    # Frame access
    # ------------------------------------------------------------------
    def get_latest_frame(self) -> "np.ndarray | None":
        with self._lock:
            return self._latest_frame.copy() if self._latest_frame is not None else None

    def get_fps(self) -> float:
        return self._fps

    # ------------------------------------------------------------------
    # Single capture (snapshot)
    # ------------------------------------------------------------------
    def capture_snapshot(self) -> "np.ndarray | None":
        """
        Request a single JPEG from /capture.
        Returns BGR numpy array or None on failure.
        """
        url = self._base_url + self.CAPTURE_PATH
        try:
            req = urllib.request.Request(url, headers={"Connection": "close"})
            with urllib.request.urlopen(req, timeout=5) as resp:
                data = resp.read()
            arr = np.frombuffer(data, dtype=np.uint8)
            frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            return frame
        except Exception as e:
            self._error_msg = f"Snapshot failed: {e}"
            return None

    # ------------------------------------------------------------------
    # Distance reading
    # ------------------------------------------------------------------
    def get_distance_cm(self) -> float:
        """
        Read distance from ESP32 ultrasonic sensor endpoint.
        Returns distance in cm, or 0.0 if unavailable.
        """
        url = self._base_url + self.DISTANCE_PATH
        try:
            with urllib.request.urlopen(url, timeout=2) as resp:
                data = json.loads(resp.read().decode())
            dist = float(data.get("distance_cm", 0))
            self._latest_distance_cm = dist
            return dist
        except Exception:
            return self._latest_distance_cm   # return last known

    # ------------------------------------------------------------------
    # MJPEG stream loop (background thread)
    # ------------------------------------------------------------------
    def _stream_loop(self):
        url = self._base_url + self.STREAM_PATH
        while self._running:
            try:
                req = urllib.request.Request(
                    url,
                    headers={"Connection": "keep-alive"}
                )
                with urllib.request.urlopen(req, timeout=10) as stream:
                    self._connected = True
                    self._error_msg = ""
                    buf = b""
                    while self._running:
                        chunk = stream.read(4096)
                        if not chunk:
                            break
                        buf += chunk
                        # MJPEG frames are delimited by JPEG SOI/EOI markers
                        start = buf.find(b"\xff\xd8")
                        end   = buf.find(b"\xff\xd9")
                        if start != -1 and end != -1 and end > start:
                            jpg = buf[start:end + 2]
                            buf = buf[end + 2:]
                            arr   = np.frombuffer(jpg, dtype=np.uint8)
                            frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                            if frame is not None:
                                with self._lock:
                                    self._latest_frame = frame
                                self._frame_count += 1
                                now = time.time()
                                if now - self._fps_time >= 1.0:
                                    self._fps = self._frame_count / (now - self._fps_time)
                                    self._frame_count = 0
                                    self._fps_time = now
                                if self.on_frame:
                                    self.on_frame(frame)
            except urllib.error.URLError as e:
                self._connected = False
                self._error_msg = f"Connection failed: {e.reason}"
                time.sleep(2)
            except Exception as e:
                self._connected = False
                self._error_msg = f"Stream error: {e}"
                time.sleep(2)

        self._connected = False
