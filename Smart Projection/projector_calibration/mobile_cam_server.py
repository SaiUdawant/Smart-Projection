"""
Mobile Camera HTTP Server
=========================
Runs a lightweight Flask server on the local network.
The phone opens the IP:port in its browser, takes a photo,
and the server saves it and notifies the main app via callback.

Usage (called from app.py):
    server = MobileCamServer(on_image_received=callback)
    server.start()   # non-blocking, runs in background thread
    server.stop()
    ip, port = server.get_address()
"""
from __future__ import annotations
import threading
import socket
import os
import io
import logging
from typing import Callable

import numpy as np
import cv2
from flask import Flask, request, jsonify, render_template_string
from flask_cors import CORS

# Suppress Flask startup banner
log = logging.getLogger("werkzeug")
log.setLevel(logging.ERROR)

# -----------------------------------------------------------------------
# HTML page served to the phone browser
# -----------------------------------------------------------------------
_MOBILE_PAGE = """
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0, user-scalable=no">
  <title>Projector Cam</title>
  <style>
    * { box-sizing: border-box; margin: 0; padding: 0; }
    body { background: #111; color: #eee; font-family: sans-serif;
           display: flex; flex-direction: column; align-items: center;
           justify-content: center; min-height: 100vh; padding: 20px; }
    h2  { margin-bottom: 16px; font-size: 1.3rem; color: #4fc3f7; }
    p   { font-size: 0.9rem; color: #aaa; margin-bottom: 20px; text-align: center; }
    #preview { width: 100%; max-width: 480px; border-radius: 8px;
               background: #222; min-height: 200px; margin-bottom: 16px; }
    input[type=file] { display: none; }
    .btn { width: 100%; max-width: 480px; padding: 16px; border: none;
           border-radius: 8px; font-size: 1.1rem; font-weight: bold;
           cursor: pointer; margin-bottom: 12px; }
    #captureBtn { background: #1976d2; color: white; }
    #sendBtn    { background: #2e7d32; color: white; display: none; }
    #status     { font-size: 0.95rem; color: #80cbc4; margin-top: 8px; }
  </style>
</head>
<body>
  <h2>📷 Projector Calibration Camera</h2>
  <p>Point your phone at the projection surface so the entire white rectangle is visible, then capture.</p>
  <img id="preview" alt="Preview will appear here" />
  <button class="btn" id="captureBtn" onclick="document.getElementById('fileInput').click()">
    📸 Take / Choose Photo
  </button>
  <input type="file" id="fileInput" accept="image/*" capture="environment">
  <button class="btn" id="sendBtn" id="sendBtn" onclick="sendPhoto()">
    ✅ Send to Software
  </button>
  <div id="status">Waiting for photo...</div>

  <script>
    let selectedFile = null;
    document.getElementById('fileInput').addEventListener('change', function(e) {
      selectedFile = e.target.files[0];
      if (!selectedFile) return;
      const reader = new FileReader();
      reader.onload = ev => {
        document.getElementById('preview').src = ev.target.result;
        document.getElementById('sendBtn').style.display = 'block';
        document.getElementById('status').textContent = 'Photo ready — tap Send to Software';
      };
      reader.readAsDataURL(selectedFile);
    });

    function sendPhoto() {
      if (!selectedFile) return;
      document.getElementById('status').textContent = 'Sending...';
      const fd = new FormData();
      fd.append('image', selectedFile);
      fetch('/upload', { method: 'POST', body: fd })
        .then(r => r.json())
        .then(d => {
          document.getElementById('status').textContent =
            d.ok ? '✅ Received! Check the software.' : '❌ Error: ' + d.error;
        })
        .catch(() => {
          document.getElementById('status').textContent = '❌ Connection failed.';
        });
    }
  </script>
</body>
</html>
"""


class MobileCamServer:
    def __init__(
        self,
        on_image_received: "Callable[[np.ndarray], None] | None" = None,
        port: int = 5050,
    ):
        self._callback = on_image_received
        self._port = port
        self._thread: "threading.Thread | None" = None
        self._app = Flask(__name__)
        CORS(self._app)
        self._last_image: "np.ndarray | None" = None
        self._running = False
        self._register_routes()

    def _register_routes(self):
        app = self._app

        @app.route("/")
        def index():
            return render_template_string(_MOBILE_PAGE)

        @app.route("/upload", methods=["POST"])
        def upload():
            if "image" not in request.files:
                return jsonify({"ok": False, "error": "No image field"})
            file = request.files["image"]
            data = file.read()
            if not data:
                return jsonify({"ok": False, "error": "Empty file"})
            try:
                arr = np.frombuffer(data, dtype=np.uint8)
                img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                if img is None:
                    return jsonify({"ok": False, "error": "Could not decode image"})
                self._last_image = img
                if self._callback:
                    # Call on main thread via a flag — Qt signals handle thread safety
                    threading.Thread(target=self._callback, args=(img,), daemon=True).start()
                return jsonify({"ok": True})
            except Exception as e:
                return jsonify({"ok": False, "error": str(e)})

        @app.route("/status")
        def status():
            return jsonify({"running": True})

    def start(self):
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(
            target=lambda: self._app.run(
                host="0.0.0.0", port=self._port, debug=False, use_reloader=False
            ),
            daemon=True,
        )
        self._thread.start()

    def stop(self):
        self._running = False
        # Flask dev server has no clean shutdown — daemon thread dies with app

    def get_address(self) -> tuple:
        """Returns (local_ip, port) to show the user."""
        try:
            s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            s.connect(("8.8.8.8", 80))
            ip = s.getsockname()[0]
            s.close()
        except Exception:
            ip = "127.0.0.1"
        return ip, self._port

    def get_last_image(self) -> "np.ndarray | None":
        return self._last_image
