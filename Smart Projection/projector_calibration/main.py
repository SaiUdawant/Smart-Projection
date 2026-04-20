"""
Entry point - Dual-Screen AI-Based Projector Calibration Software
Run: python main.py
"""
from __future__ import annotations
import sys
import os

# Ensure modules are importable when running from the project root
sys.path.insert(0, os.path.dirname(__file__))

from PyQt5.QtWidgets import QApplication
from PyQt5.QtCore import Qt
from app import MainWindow


def main():
    # Enable high-DPI scaling
    QApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)
    QApplication.setAttribute(Qt.AA_UseHighDpiPixmaps, True)

    app = QApplication(sys.argv)
    app.setApplicationName("Projector Calibration")
    app.setStyle("Fusion")

    window = MainWindow()

    # Pin control panel to primary screen (Screen 0) always
    primary = app.screens()[0]
    geo = primary.availableGeometry()
    window.setGeometry(geo.x() + 40, geo.y() + 40,
                       min(1300, geo.width() - 80),
                       min(800, geo.height() - 80))
    window.show()
    window.raise_()
    window.activateWindow()

    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
