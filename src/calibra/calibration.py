from pathlib import Path

import cv2
from PySide6 import QtWidgets as W
from PySide6.QtCore import QSize, QThread, Signal
from PySide6.QtGui import QIcon

from . import core
from .phone import receive
from .widgets import Page, button, label, pix, row, spin


class Detection(QThread):
    def __init__(self, paths, pattern):
        super().__init__()
        self.paths = paths
        self.pattern = pattern
        self.items = []

    def run(self):
        for path in self.paths:
            if self.isInterruptionRequested():
                break
            try:
                img = core.read(path)
                thumb = cv2.resize(
                    img, None, fx=100 / max(img.shape), fy=100 / max(img.shape)
                )
                self.items.append(
                    (path, thumb, img.shape[1::-1], core.detect(img, self.pattern))
                )
            except (ValueError, OSError, cv2.error):
                self.items.append((path, None, None, None))


class Calibration(Page):
    busy = Signal(bool)
    saved = Signal(str)

    def __init__(self):
        super().__init__(
            "Import several views of the checkerboard at different angles."
        )
        self.paths = []
        self.worker = None
        self.strip = W.QListWidget()
        self.strip.setFlow(W.QListView.Flow.LeftToRight)
        self.strip.setIconSize(QSize(92, 72))
        self.strip.setFixedHeight(104)
        self.strip.setViewMode(W.QListView.ViewMode.IconMode)
        self.strip.setWrapping(False)
        self.strip.setMovement(W.QListView.Movement.Static)
        self.strip.currentRowChanged.connect(self.preview)
        self.left.addWidget(self.strip)
        self.left.addLayout(
            row(
                button("Import images", self.choose, "images"),
                button("Phone capture", self.phone, "mobile-alt"),
                None,
                button("Remove", self.remove, "minus"),
                button("Clear", self.clear),
            )
        )
        self.x = spin(3, 40, 9)
        self.y = spin(3, 40, 6)
        self.square = W.QDoubleSpinBox()
        self.square.setRange(0.01, 10000)
        self.square.setValue(30)
        self.square.setSuffix(" mm")
        self.name = W.QLineEdit()
        self.name.setPlaceholderText("Camera name")
        self.side.addWidget(label("Checkerboard", "head"))
        self.side.addLayout(row(label("Inner corners"), self.x, label("×"), self.y))
        self.side.addLayout(row(label("Square size"), self.square))
        self.side.addWidget(button("Detect corners", self.scan, "crosshairs"))
        self.side.addWidget(label("Detection", "head"))
        self.summary = label("No images yet", "note")
        self.bar = W.QProgressBar()
        self.bar.setTextVisible(False)
        self.side.addWidget(self.summary)
        self.side.addWidget(self.bar)
        self.side.addWidget(label("Save profile as", "head"))
        self.side.addWidget(self.name)
        self.run_button = button("Calibrate camera", self.run, "play", True)
        self.side.addWidget(self.run_button)
        self.side.addStretch()
        for field in (self.x, self.y):
            field.valueChanged.connect(self.invalidate)
        self.clear()

    def camera(self, name, profile):
        self.clear()
        self.name.setText(name)
        if profile:
            x, y = profile["pattern_size"]
            self.x.setValue(x)
            self.y.setValue(y)
            self.square.setValue(profile["square_size"])

    def invalidate(self):
        self.run_button.setEnabled(False)
        self.bar.setValue(0)
        self.items = []
        self.strip.clear()
        self.caption.setText("Preview")
        self.view.empty(
            "Import checkerboard photos"
            if not self.paths
            else "Select Detect corners to refresh"
        )
        self.summary.setText(f"{len(self.paths)} images")

    def clear(self):
        self.paths = []
        self.invalidate()

    def choose(self):
        paths, _ = W.QFileDialog.getOpenFileNames(
            self,
            "Checkerboards",
            str(core.DATA / "images"),
            "Images (*.jpg *.jpeg *.png *.bmp)",
        )
        if paths:
            self.add(paths)

    def phone(self):
        paths = receive(self, False)
        if paths:
            self.add(paths)

    def add(self, paths):
        self.paths = list(dict.fromkeys(self.paths + paths))
        self.scan()

    def remove(self):
        i = self.strip.currentRow()
        if i >= 0:
            self.paths.pop(i)
            self.scan()

    def scan(self):
        self.invalidate()
        if not self.paths:
            return
        self.setEnabled(False)
        self.busy.emit(True)
        self.summary.setText("Detecting corners…")
        self.bar.setRange(0, 0)
        self.worker = Detection(self.paths, (self.x.value(), self.y.value()))
        self.worker.finished.connect(self.done)
        self.worker.start()

    def done(self):
        self.setEnabled(True)
        self.busy.emit(False)
        self.items = self.worker.items
        self.size = next((size for _, _, size, p in self.items if p is not None), None)
        self.valid = []
        for i, (path, thumb, size, p) in enumerate(self.items):
            ok = p is not None and size == self.size
            if ok:
                self.valid.append(p)
            item = W.QListWidgetItem(("✓ " if ok else "⚠ ") + str(i + 1))
            if thumb is not None:
                item.setIcon(QIcon(pix(thumb)))
            item.setToolTip(Path(path).name)
            self.strip.addItem(item)
        self.strip.setCurrentRow(0)
        n = len(self.valid)
        self.bar.setRange(0, len(self.paths))
        self.bar.setValue(n)
        self.summary.setText(
            f"{n} of {len(self.paths)} usable views\n"
            + (
                "Review corners before saving."
                if n >= 3
                else "Use at least 3 matching views."
            )
        )
        self.run_button.setEnabled(n >= 3)

    def preview(self, i):
        if i < 0:
            return
        path, thumb, size, p = self.items[i]
        self.caption.setText(Path(path).name[:38])
        if thumb is None:
            return self.view.empty("Unreadable image")
        img = core.read(path)
        if p is not None:
            for x, y in p:
                cv2.circle(
                    img,
                    (round(x), round(y)),
                    max(4, max(size) // 170),
                    (255, 240, 0),
                    -1,
                )
        if p is None or size != self.size:
            self.caption.setText(
                "Excluded · " + ("No corners" if p is None else "Resolution mismatch")
            )
        self.view.display(img)

    def run(self):
        name = self.name.text().strip()
        if not name:
            return self.error("Enter a camera name.")
        if (
            name in core.profiles()
            and W.QMessageBox.question(self, "Save camera", f"Replace profile {name}?")
            != W.QMessageBox.StandardButton.Yes
        ):
            return
        try:
            profile = core.calibrate(
                self.valid,
                self.size,
                (self.x.value(), self.y.value()),
                self.square.value(),
            )
            core.save(name, profile)
            self.saved.emit(name)
            self.summary.setText(f"Saved · RMS error {profile['rms']:.3f} px")
        except (ValueError, OSError, cv2.error) as e:
            self.error(e)
