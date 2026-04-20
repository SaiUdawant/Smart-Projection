# Dual-Screen AI-Based Projector Calibration Software

A real-time desktop application that captures your laptop screen, detects the physical dimensions of a projection surface using computer vision, and outputs a geometrically corrected, accurately sized image to a projector connected via HDMI on an extended display.

Runs fully offline. No cloud services. No browser required on the host machine.

---

## Table of Contents

- [Overview](#overview)
- [Features](#features)
- [System Requirements](#system-requirements)
- [Installation](#installation)
- [Project Structure](#project-structure)
- [Control Panel Layout](#control-panel-layout)
- [How It Works](#how-it-works)
- [Usage Guide](#usage-guide)
  - [Step 1 — Mobile Camera Calibration](#step-1--mobile-camera-calibration)
  - [Step 2 — ESP32-S3 CAM (Optional)](#step-2--esp32-s3-cam-optional)
  - [Step 3 — Run the Projection Pipeline](#step-3--run-the-projection-pipeline)
- [ESP32 Arduino Firmware](#esp32-arduino-firmware)
- [Detection Algorithm Pipeline](#detection-algorithm-pipeline)
- [Image Adjustments Reference](#image-adjustments-reference)
- [Keyboard Shortcuts](#keyboard-shortcuts)
- [Module Reference](#module-reference)
- [Calibration File Format](#calibration-file-format)
- [Troubleshooting](#troubleshooting)

---

## Overview

```
┌─────────────────────────────────────────────────────────────────┐
│                     CALIBRATION PHASE                           │
│                                                                 │
│  Phone Browser  ──► Flask Server (port 5050)                   │
│       or                    │                                   │
│  ESP32-S3 CAM  ─────────────┘                                  │
│                             │                                   │
│                    Photo of projection surface                  │
│                             │                                   │
│              ┌──────────────▼──────────────────┐               │
│              │   9-Step CV Detection Pipeline   │               │
│              │  White mask + Canny + Harris +   │               │
│              │  Shi-Tomasi + FAST + Hough Lines │               │
│              │  + Subpixel refinement           │               │
│              └──────────────┬──────────────────┘               │
│                             │                                   │
│              Corners + Aspect ratio + Real-world size           │
│              Homography H: flat_rect → distorted_quad           │
└─────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────┐
│                     PROJECTION PHASE  (~30 fps)                 │
│                                                                 │
│  Screen Capture (mss)                                           │
│       │                                                         │
│       ▼                                                         │
│  Resize to detected display dimensions (INTER_LANCZOS4)         │
│       │                                                         │
│       ▼                                                         │
│  Image Adjustments (brightness/contrast/gamma/temp/zoom/pan)    │
│       │                                                         │
│       ▼                                                         │
│  Perspective pre-warp (warpPerspective with H)                  │
│       │                                                         │
│       ▼                                                         │
│  Projector Window → Screen 2 (HDMI extended display)            │
└─────────────────────────────────────────────────────────────────┘
```

---

## Features

| Feature | Details |
|---------|---------|
| Real-time screen casting | Captures Screen 1, projects on Screen 2 at up to 30 fps |
| Accurate display detection | 9-step CV pipeline with 6 algorithms voting on corners |
| Perspective correction | Homography pre-warping cancels keystone distortion |
| Mobile camera input | Phone connects via Wi-Fi browser — no app install needed |
| ESP32-S3 CAM integration | Live MJPEG stream + distance sensor support |
| Real-world size estimation | Pinhole camera FOV model computes physical display dimensions |
| Draggable corner handles | Fine-tune detected corners directly on the photo preview |
| Test patterns | Grid, Crosshair, Color Bars, White, Black |
| Save / Load calibration | Persist homography to `.npz`, reload without recalibrating |
| Image adjustments | Brightness, Contrast, Gamma, Color Temperature, Zoom, Pan |
| Freeze frame | Pause projector output while adjusting settings |
| Screen isolation | Control panel locked to primary screen; projector output on extended screen only |
| Progressive UI reveal | Mobile Camera and ESP32 sections only show controls after activation |

---

## System Requirements

| Component | Requirement |
|-----------|-------------|
| OS | Windows 10/11 (primary), Linux/macOS compatible |
| Python | 3.9 or higher (tested on 3.11) |
| Display | Dual monitor — laptop screen + HDMI projector as extended display |
| Camera | Phone on same Wi-Fi, or ESP32-S3 CAM module |
| RAM | 4 GB minimum, 8 GB recommended |
| Network | Local Wi-Fi (phone/ESP32 and laptop on same network) |

---

## Installation

```bash
# Navigate to the project folder
cd projector_calibration

# Install all dependencies
pip install -r requirements.txt

# Run
python main.py
```

### Dependencies (`requirements.txt`)

```
opencv-python>=4.8.0
numpy>=1.24.0
PyQt5>=5.15.0
mss>=9.0.1
Pillow>=10.0.0
imutils>=0.5.4
pyautogui>=0.9.54
flask>=3.0.0
flask-cors>=4.0.0
ultralytics>=8.0.0
qrcode[pil]>=8.0
```

---

## Project Structure

```
projector_calibration/
│
├── main.py                    # Entry point — high-DPI aware PyQt5 launch
├── app.py                     # MainWindow — UI, pipeline, all event handlers
├── mobile_cam_server.py       # Flask HTTP server for phone camera (port 5050)
├── requirements.txt
├── README.md
│
└── modules/
    ├── screen_capture.py      # Real-time screen grab via mss (BGRA → BGR)
    ├── webcam_input.py        # Local webcam input (legacy/fallback)
    ├── display_detector.py    # Full 9-step CV detection pipeline
    ├── geometry_analyzer.py   # Harris, Shi-Tomasi, FAST, Hough, distance model
    ├── calibration.py         # Homography compute + apply + save/load
    ├── image_processor.py     # Brightness/contrast/gamma/temp/zoom + test patterns
    ├── renderer.py            # Fullscreen Qt window locked to extended screen
    ├── corner_widget.py       # Draggable corner handle preview (QLabel subclass)
    └── esp32_cam.py           # ESP32-S3 MJPEG stream client (background thread)
```

---

## Control Panel Layout

```
┌──────────────────────────────────────────────────────────────────────┐
│  LEFT PANEL (3/4 width)          │  RIGHT PANEL (1/4 width, scroll) │
│                                  │                                   │
│  ┌─ Screen Capture Preview ────┐ │  ┌─ Mobile Camera ─────────────┐ │
│  │  Live screen cast preview   │ │  │  [Start Mobile Server]      │ │
│  └─────────────────────────────┘ │  │  ── after server starts ──  │ │
│                                  │  │  URL field (selectable)      │ │
│  ┌─ Mobile Camera — Detected ──┐ │  │  [Copy URL to Clipboard]    │ │
│  │  Photo / annotated result   │ │  │  QR Code (220×220)          │ │
│  │  with TL/TR/BR/BL handles   │ │  │  [Load Photo from File]     │ │
│  │  (drag to fine-tune)        │ │  │  [Detect Display Size]      │ │
│  │                             │ │  │  [Reset Detection]          │ │
│  │  Detection info text        │ │  │  [Stop Server]              │ │
│  └─────────────────────────────┘ │  └─────────────────────────────┘ │
│                                  │                                   │
│                                  │  ┌─ ESP32-S3 CAM ──────────────┐ │
│                                  │  │  IP: [___] Port: [80]       │ │
│                                  │  │  [Start Realtime]  (orange) │ │
│                                  │  │  ── after Start Realtime ── │ │
│                                  │  │  [Stop Realtime]            │ │
│                                  │  │  Live preview (160px)       │ │
│                                  │  │  Status / FPS               │ │
│                                  │  │  Distance: -- cm  [Read]    │ │
│                                  │  │  Manual dist (cm): [0]      │ │
│                                  │  │  [Take Picture] [Analyze]   │ │
│                                  │  └─────────────────────────────┘ │
│                                  │                                   │
│                                  │  ┌─ Source ────────────────────┐ │
│                                  │  │  Capture Monitor            │ │
│                                  │  │  Projector Screen           │ │
│                                  │  └─────────────────────────────┘ │
│                                  │                                   │
│                                  │  ┌─ Pipeline ──────────────────┐ │
│                                  │  │  [Start]  [Stop]  [Freeze]  │ │
│                                  │  │  FPS: --  Status: Idle      │ │
│                                  │  └─────────────────────────────┘ │
│                                  │                                   │
│                                  │  ┌─ Test Pattern ──────────────┐ │
│                                  │  │  [Live Screen Cast ▼]       │ │
│                                  │  └─────────────────────────────┘ │
│                                  │                                   │
│                                  │  ┌─ Calibration ───────────────┐ │
│                                  │  │  [Reset] [Save Cal][Load Cal]│ │
│                                  │  │  Status: Not calibrated     │ │
│                                  │  └─────────────────────────────┘ │
│                                  │                                   │
│                                  │  ┌─ Image Adjustments ─────────┐ │
│                                  │  │  Brightness  ────────       │ │
│                                  │  │  Contrast    ────────       │ │
│                                  │  │  Gamma       ────────       │ │
│                                  │  │  Color Temp  ────────       │ │
│                                  │  │  [Reset Adjustments]        │ │
│                                  │  └─────────────────────────────┘ │
│                                  │                                   │
│                                  │  ┌─ Zoom / Pan ────────────────┐ │
│                                  │  │  Zoom   ────────            │ │
│                                  │  │  Pan X  ────────            │ │
│                                  │  │  Pan Y  ────────            │ │
│                                  │  │  [Reset Zoom/Pan]           │ │
│                                  │  └─────────────────────────────┘ │
└──────────────────────────────────────────────────────────────────────┘
```

---

## How It Works

### Screen Capture
`mss` grabs the selected monitor at up to 30 fps. The captured BGRA frame is converted to BGR and resized to the detected display dimensions using `INTER_LANCZOS4` (highest quality downscaling).

### Projector Window Placement
A `Qt.Tool | Qt.FramelessWindowHint` window with the main window as explicit parent is created. `windowHandle().setScreen()` is called 80ms after `show()` to reliably target the correct physical display on Windows laptops. The control panel is locked to the primary screen via `moveEvent` snapping.

### Progressive UI Reveal
- **Mobile Camera section**: only "Start Mobile Server" is visible. All other controls (URL, QR code, photo buttons) appear after the server starts, and hide again after "Stop Server".
- **ESP32-S3 CAM section**: only IP, Port, and "Start Realtime" are visible. All other controls (live preview, distance, Take Picture, Analyze) appear after "Start Realtime" is clicked, and hide after "Stop Realtime".

---

## Detection Algorithm Pipeline

The 9-step pipeline runs on a single photo from the phone or ESP32:

| Step | Algorithm | Purpose |
|------|-----------|---------|
| 1 | Orientation fix | Rotate portrait photos to landscape |
| 2 | Bilateral filter | Remove sensor noise while preserving projection boundary edges |
| 3 | White region mask | LAB luminance (CLAHE + adaptive threshold + Otsu) AND HSV low-saturation AND high-value — isolates the bright, desaturated projection surface |
| 4 | Canny edge detection | Auto-tuned thresholds from gradient percentiles at the white region boundary |
| 5 | Fused mask | OR of Canny edges + white region boundary for maximum robustness |
| 6 | Quad detection | Contour → multi-epsilon `approxPolyDP` → convexity + angle validation → scored by solidity/area/angle |
| 7 | Geometry analysis | Harris + Shi-Tomasi + FAST corners vote; Hough line intersections vote; weighted centroid fusion |
| 8 | Subpixel refinement | `cornerSubPix` on Sobel gradient image — ±0.1px accuracy |
| 9 | Perspective measurement | `warpPerspective` dewarps quad to flat rectangle; measures true aspect ratio independent of camera angle |

**Confidence scoring** combines quad solidity/angle score (60%) with dewarped image brightness/uniformity (40%). Green = ≥70%, orange = <70%.

### Homography Direction
```
H maps: flat_rect → distorted_quad   (forward distortion model)

Apply H to screen capture BEFORE sending to projector:
  warpPerspective(screen_frame, H) → pre-distorted frame
  Projector projects pre-distorted frame → surface shows flat image
```

---

## Usage Guide

### Step 1 — Mobile Camera Calibration

1. Connect phone and laptop to the **same Wi-Fi network**
2. Click **"Start Mobile Server"** in the right panel
3. The URL (e.g. `http://192.168.1.x:5050`) appears in a styled field — scan the QR code or type the URL in your phone browser
4. On the phone page: tap **"Take / Choose Photo"**
   - Point at the projection surface — the full white rectangle must be visible with a dark border around it
   - Tap **"Send to Software"**
5. Back in the software, click **"Detect Display Size"**
6. The annotated photo shows detected corners (TL/TR/BR/BL), confidence %, estimated distance, and physical size
7. Drag any corner handle to fine-tune if needed
8. Click **"Stop Server"** when done

**Tips for best detection accuracy:**
- Darken the room slightly — reduces false white regions from windows/walls
- Ensure the full projection rectangle is in frame with visible dark border
- Hold phone steady — motion blur reduces confidence
- Aim for confidence ≥ 70% (shown in green in the status bar)
- If detection fails, try from a slightly different angle

### Step 2 — ESP32-S3 CAM (Optional)

1. Flash your ESP32-S3 with the MJPEG server sketch (see [ESP32 Arduino Firmware](#esp32-arduino-firmware))
2. Connect ESP32 to the same Wi-Fi network as the laptop
3. Enter the ESP32's IP address and port (default 80) in the control panel
4. Click **"Start Realtime"** — button turns green, live feed appears in the preview box
5. Point the ESP32 camera at the projection surface
6. Click **"Take Picture"** — captures a snapshot from the live stream
7. Optionally click **"Read"** to pull distance from the ultrasonic sensor, or type a manual distance in cm
8. Click **"Analyze"** — runs the full 9-step detection pipeline with distance-based real-world sizing
9. Click **"Stop Realtime"** to end the stream and hide all ESP32 controls

### Step 3 — Run the Projection Pipeline

1. Select **Capture Monitor** — the screen to cast (usually Monitor 1, your laptop screen)
2. Select **Projector Screen** — the extended screen connected to the projector (usually Screen 1 [Extended])
3. Click **"Start"** or press `Space`
4. The projector window opens on the extended screen after ~200ms
5. Use **"Grid"** test pattern first to verify the output fills the screen correctly
6. Switch to **"Live Screen Cast"** for normal operation
7. Adjust sliders as needed (Brightness, Contrast, Gamma, Color Temp, Zoom, Pan)
8. Click **"Stop"** or press `Escape` to end

---

## ESP32 Arduino Firmware

Your ESP32-S3 sketch must expose these HTTP endpoints. A complete reference sketch:

```cpp
#include "esp_camera.h"
#include <WiFi.h>
#include <WebServer.h>

const char* ssid     = "YOUR_WIFI_SSID";
const char* password = "YOUR_WIFI_PASSWORD";

WebServer server(80);

// ── /stream — MJPEG multipart stream ─────────────────────────────────
void handleStream() {
  WiFiClient client = server.client();
  client.println("HTTP/1.1 200 OK");
  client.println("Content-Type: multipart/x-mixed-replace; boundary=frame");
  client.println("Access-Control-Allow-Origin: *");
  client.println();

  while (client.connected()) {
    camera_fb_t* fb = esp_camera_fb_get();
    if (!fb) { delay(10); continue; }

    client.println("--frame");
    client.println("Content-Type: image/jpeg");
    client.print("Content-Length: ");
    client.println(fb->len);
    client.println();
    client.write(fb->buf, fb->len);
    client.println();

    esp_camera_fb_return(fb);
    delay(66);   // ~15 fps
  }
}

// ── /capture — single JPEG snapshot ──────────────────────────────────
void handleCapture() {
  camera_fb_t* fb = esp_camera_fb_get();
  if (!fb) { server.send(500, "text/plain", "Camera error"); return; }
  server.sendHeader("Access-Control-Allow-Origin", "*");
  server.send_P(200, "image/jpeg", (const char*)fb->buf, fb->len);
  esp_camera_fb_return(fb);
}

// ── /distance — ultrasonic sensor JSON (optional) ────────────────────
#define TRIG_PIN 12
#define ECHO_PIN 13

float readUltrasonic() {
  digitalWrite(TRIG_PIN, LOW);  delayMicroseconds(2);
  digitalWrite(TRIG_PIN, HIGH); delayMicroseconds(10);
  digitalWrite(TRIG_PIN, LOW);
  long duration = pulseIn(ECHO_PIN, HIGH, 30000);
  return duration * 0.034 / 2.0;   // cm
}

void handleDistance() {
  float dist = readUltrasonic();
  String json = "{\"distance_cm\":" + String(dist, 1) + "}";
  server.sendHeader("Access-Control-Allow-Origin", "*");
  server.send(200, "application/json", json);
}

void setup() {
  Serial.begin(115200);

  // Camera init (adjust pins for your ESP32-S3 board)
  camera_config_t config;
  config.ledc_channel = LEDC_CHANNEL_0;
  config.ledc_timer   = LEDC_TIMER_0;
  config.pin_d0 = 5;  config.pin_d1 = 18; config.pin_d2 = 19;
  config.pin_d3 = 21; config.pin_d4 = 36; config.pin_d5 = 39;
  config.pin_d6 = 34; config.pin_d7 = 35;
  config.pin_xclk  = 0;  config.pin_pclk  = 22;
  config.pin_vsync = 25; config.pin_href  = 23;
  config.pin_sscb_sda = 26; config.pin_sscb_scl = 27;
  config.pin_pwdn  = 32; config.pin_reset = -1;
  config.xclk_freq_hz = 20000000;
  config.pixel_format = PIXFORMAT_JPEG;
  config.frame_size   = FRAMESIZE_VGA;   // 640x480
  config.jpeg_quality = 12;
  config.fb_count     = 2;
  esp_camera_init(&config);

  // Ultrasonic pins
  pinMode(TRIG_PIN, OUTPUT);
  pinMode(ECHO_PIN, INPUT);

  // Wi-Fi
  WiFi.begin(ssid, password);
  while (WiFi.status() != WL_CONNECTED) { delay(500); Serial.print("."); }
  Serial.println("\nIP: " + WiFi.localIP().toString());

  // Routes
  server.on("/stream",   handleStream);
  server.on("/capture",  handleCapture);
  server.on("/distance", handleDistance);
  server.begin();
}

void loop() {
  server.handleClient();
}
```

### Endpoints Summary

| Endpoint | Method | Response | Used for |
|----------|--------|----------|---------|
| `/stream` | GET | `multipart/x-mixed-replace` MJPEG | Live preview in software |
| `/capture` | GET | `image/jpeg` | Take Picture snapshot |
| `/distance` | GET | `{"distance_cm": 145.2}` | Real-world size calculation |

---

## Image Adjustments Reference

| Control | Range | Default | Effect |
|---------|-------|---------|--------|
| Brightness | -100 to +100 | 0 | Additive pixel offset |
| Contrast | 0.5× to 2.0× | 1.0× | Multiplicative scale |
| Gamma | 0.3 to 3.0 | 1.0 | LUT-based gamma curve |
| Color Temp | -100 (cool) to +100 (warm) | 0 | Shifts R/B channels ±40 DN |
| Zoom | 1.0× to 3.0× | 1.0× | Centre crop + resize |
| Pan X / Y | -500 to +500 px | 0 | Offset after zoom crop |

---

## Keyboard Shortcuts

| Key | Action |
|-----|--------|
| `Space` | Start pipeline |
| `Escape` | Stop pipeline |
| `F` | Toggle freeze frame |
| `R` | Reset calibration |

---

## Module Reference

### `display_detector.py` — `DisplayDetector`

| Method | Description |
|--------|-------------|
| `detect(image)` | Full 9-step pipeline. Returns `{success, corners, pixel_w, pixel_h, aspect_ratio, confidence, annotated, dewarped, geometry}` |
| `compute_output_size(screen_w, screen_h)` | Fits detected aspect ratio inside projector screen, returns `(out_w, out_h)` with even dimensions |
| `set_known_display_width(metres)` | Improves distance estimation accuracy when physical width is known |
| `set_camera_fov(degrees)` | Set camera horizontal FOV (default 65°) |

### `geometry_analyzer.py` — `GeometryAnalyzer`

| Algorithm | Weight | Description |
|-----------|--------|-------------|
| Contour quad | 1.0 | Base anchor from contour detection |
| Hough lines | 0.8 | 4 dominant lines → 4 intersections |
| Shi-Tomasi | 0.4 | Min-eigenvalue corners near boundary |
| Harris | 0.3 | Eigenvalue-ratio corners near boundary |
| FAST | 0.2 | Segment-test corners for verification |

Distance model uses pinhole camera equation:
```
distance = display_width_m / (2 × tan(angular_width / 2))
angular_width = 2 × atan(display_pixel_width / (2 × focal_length_px))
focal_length_px = (image_width / 2) / tan(hfov / 2)
```

### `calibration.py` — `CalibrationEngine`

| Method | Description |
|--------|-------------|
| `compute_homography(corners, w, h)` | Computes `H: flat_rect → distorted_quad` using RANSAC |
| `apply_correction(frame, w, h)` | Resizes frame then applies `warpPerspective(frame, H)` |
| `save(path)` | Saves to `.npz` (homography + corners + output dimensions) |
| `load(path)` | Loads from `.npz` |
| `set_corners_manual(corners, w, h)` | Recompute from manually dragged corners |

### `esp32_cam.py` — `ESP32CamClient`

| Method | Description |
|--------|-------------|
| `start_stream()` | Starts background MJPEG thread; auto-reconnects on failure |
| `stop_stream()` | Stops the thread |
| `get_latest_frame()` | Thread-safe copy of latest BGR frame |
| `capture_snapshot()` | Single JPEG from `/capture` (5s timeout) |
| `get_distance_cm()` | JSON distance from `/distance` (2s timeout, returns last known on failure) |
| `get_fps()` | Current measured stream frame rate |
| `is_connected()` | True if stream is active |

### `mobile_cam_server.py` — `MobileCamServer`

| Method | Description |
|--------|-------------|
| `start()` | Starts Flask on `0.0.0.0:5050` in a daemon thread |
| `stop()` | Stops the server (daemon thread exits with app) |
| `get_address()` | Returns `(local_ip, port)` — IP detected via UDP socket trick |

Serves a mobile-optimised HTML page at `/` with camera capture and upload. Receives photos at `POST /upload` as multipart form data.

### `renderer.py` — `ProjectorWindow`

| Method | Description |
|--------|-------------|
| `update_frame(bgr)` | Push frame to projector (ignored when frozen) |
| `force_frame(bgr)` | Push frame regardless of freeze state (test patterns) |
| `set_frozen(bool)` | Pause/resume frame updates |
| `set_black()` | Clear to black (called on stop) |

Window placement sequence:
1. `setParent(main_window, Qt.Tool | Qt.FramelessWindowHint)` — child tool window, no taskbar entry
2. `move(screen.x, screen.y)` + `resize(w, h)` + `show()`
3. After 80ms: `windowHandle().setScreen(target)` + `showFullScreen()`
4. After 130ms: `parent.raise_()` + `parent.activateWindow()` — return focus to control panel

---

## Calibration File Format

Saved as NumPy `.npz` archive:

```python
np.savez("calibration.npz",
    homography = H,          # shape (3,3) float64
    corners    = corners,    # shape (4,2) float32  [TL, TR, BR, BL]
    out_w      = [1920],     # output width at calibration time
    out_h      = [1080],     # output height at calibration time
)
```

Load manually:
```python
import numpy as np
data = np.load("calibration.npz")
H       = data["homography"]   # (3,3)
corners = data["corners"]      # (4,2)
out_w   = int(data["out_w"][0])
out_h   = int(data["out_h"][0])
```

---

## Troubleshooting

| Problem | Cause | Solution |
|---------|-------|----------|
| Projector window on wrong screen | Wrong screen selected | Choose "Screen 1 [Extended]" in Source Settings |
| Control panel on extended screen | Window dragged off primary | Panel snaps back automatically via `moveEvent` |
| Detection confidence < 70% | Poor lighting or blur | Darken room, hold phone steady, ensure full white rectangle visible |
| "No display detected" | No visible dark border | Move back so dark wall/floor is visible around the projection |
| ESP32 "Connection failed" | Wrong IP or not on same Wi-Fi | Check IP in Serial Monitor, verify same network |
| Mobile server URL unreachable | Windows Firewall blocking | Allow Python through firewall, or allow port 5050 inbound |
| Projector output is black | Window not yet initialized | Wait 200ms after Start; check pipeline status label |
| Low FPS (< 15) | Heavy processing | Close other apps; reduce capture resolution |
| Aspect ratio wrong after calibration | Camera held at extreme angle | Retake photo more straight-on; use manual distance input |
| QR code not scanning | Low contrast on screen | Increase screen brightness; move phone closer |
| ESP32 stream freezes | Network congestion | Reduce JPEG quality in firmware (`jpeg_quality = 15`) |
