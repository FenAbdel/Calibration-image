import csv

import cv2
import numpy as np
from PySide6 import QtWidgets as W
from PySide6.QtCore import Signal

from . import core
from .widgets import Page, button, label, row

CYAN = (255, 236, 0)


class Coordinates(Page):
    reference = Signal(object)

    def __init__(self):
        super().__init__(
            "Open a checkerboard reference, then measure on the same plane with the camera fixed."
        )
        self.distance = W.QCheckBox("Distance")
        self.distance.setChecked(True)
        self.left.addLayout(
            row(
                button("Open reference", self.open_reference, "chess-board"),
                button("Open image", self.open_image, "image"),
                None,
                self.distance,
                button("Undo", self.undo, "undo"),
            )
        )
        self.side.addWidget(label("Measurements", "head"))
        self.info = label("Open a reference", "note")
        self.side.addWidget(self.info)
        self.table = W.QTableWidget(0, 3)
        self.table.setHorizontalHeaderLabels(["Point", "X (mm)", "Y (mm)"])
        self.table.horizontalHeader().setSectionResizeMode(
            W.QHeaderView.ResizeMode.Stretch
        )
        self.table.verticalHeader().hide()
        self.table.setEditTriggers(W.QAbstractItemView.EditTrigger.NoEditTriggers)
        self.side.addWidget(self.table, 1)
        self.result = label("", "head")
        self.side.addWidget(self.result)
        self.axes = W.QCheckBox("Show axes")
        self.axes.setChecked(True)
        self.grid = W.QCheckBox("Show grid")
        for check in (self.axes, self.grid, self.distance):
            check.toggled.connect(self.draw)
        self.side.addLayout(row(self.axes, self.grid))
        self.export = button("Export CSV", self.csv, "download", True)
        self.matrix = button("Export coordinate matrix", self.map_file)
        self.side.addWidget(self.export)
        self.side.addWidget(self.matrix)
        self.view.picked.connect(self.pick)
        self.reset(None)

    def reset(self, profile):
        self.profile = profile
        self.plane = None
        self.points = []
        self.table.setRowCount(0)
        self.export.setEnabled(False)
        self.matrix.setEnabled(False)
        self.info.setText(
            "Open a checkerboard reference"
            if profile
            else "Select a saved camera first"
        )
        self.result.clear()
        self.view.empty("Reference image")

    def open_reference(self):
        if not self.profile:
            return self.error("Select a saved camera first.")
        path = self.image_path()
        if path:
            self.load(path, True)

    def open_image(self):
        if not self.plane:
            return self.open_reference()
        path = self.image_path()
        if path:
            self.load(path, False)

    def load(self, path, reference):
        try:
            img = core.correct(core.read(path), self.profile)
            if reference:
                self.plane = core.Plane.from_image(img, self.profile)
                self.reference.emit(self.plane)
            if self.plane.shape != img.shape[:2]:
                raise ValueError("Match the reference resolution.")
            self.image = img
            self.points = []
            self.info.setText("✓ Reference ready · fixed camera")
            self.matrix.setEnabled(True)
            self.draw()
            self.view.fit()
        except (ValueError, OSError, cv2.error) as e:
            self.error(e)

    def pick(self, x, y):
        self.points.append((x, y))
        self.draw()

    def undo(self):
        if self.points:
            self.points.pop()
        self.draw()

    def draw(self):
        if not self.plane:
            return
        img = self.image.copy()
        scale = max(img.shape) / 1000

        def pixel(p):
            return tuple(np.rint(p).astype(int))

        def line(a, b, width=2):
            cv2.line(img, pixel(a), pixel(b), CYAN, width, cv2.LINE_AA)

        def text(p, s):
            for color, t in [((0, 0, 0), 4), (CYAN, 2)]:
                cv2.putText(
                    img,
                    s,
                    pixel(np.array(p) + [8, -8]),
                    0,
                    max(0.55, scale * 0.65),
                    color,
                    t,
                    cv2.LINE_AA,
                )

        nx, ny = self.profile["pattern_size"]
        grid = self.plane.pixels(
            core.grid((nx, ny), self.profile["square_size"])
        ).reshape(ny, nx, 2)
        if self.grid.isChecked():
            for seq in [*grid, *grid.transpose(1, 0, 2)]:
                line(seq[0], seq[-1], 1)
        if self.axes.isChecked():
            for p, s in [(grid[0, -1], "X"), (grid[-1, 0], "Y")]:
                line(grid[0, 0], p, 3)
                text(p, s)
        self.table.setRowCount(len(self.points))
        self.result.clear()
        self.export.setEnabled(bool(self.points))
        if self.points:
            self.world = self.plane.world(self.points)
            for i, (p, (x, y)) in enumerate(zip(self.points, self.world)):
                cv2.drawMarker(img, pixel(p), CYAN, cv2.MARKER_CROSS, 22, 3)
                text(p, f"P{i + 1}")
                for j, v in enumerate([f"P{i + 1}", f"{x:.2f}", f"{y:.2f}"]):
                    self.table.setItem(i, j, W.QTableWidgetItem(v))
            self.table.scrollToBottom()
            if len(self.points) >= 2 and self.distance.isChecked():
                a, b = self.points[-2:]
                line(a, b)
                d = np.linalg.norm(self.world[-1] - self.world[-2])
                self.result.setText(f"Distance    {d:.2f} mm")
                if np.linalg.norm(np.subtract(a, b)) > 220 * scale:
                    text(np.mean([a, b], axis=0), f"{d:.2f} mm")
        self.view.display(img, False)

    def csv(self):
        path, _ = W.QFileDialog.getSaveFileName(
            self, "Export points", "points.csv", "CSV (*.csv)"
        )
        if path:
            try:
                with open(path, "w", newline="") as f:
                    writer = csv.writer(f)
                    writer.writerow(["point", "x_mm", "y_mm"])
                    for i, p in enumerate(self.world):
                        writer.writerow([f"P{i + 1}", *p])
            except OSError as e:
                self.error(e)

    def map_file(self):
        path, _ = W.QFileDialog.getSaveFileName(
            self, "Export X,Y in mm per pixel", "map.txt", "Text (*.txt)"
        )
        if path:
            try:
                h, w = self.plane.shape
                with open(path, "w") as f:
                    for y in range(h):
                        points = np.column_stack((np.arange(w), np.full(w, y)))
                        np.savetxt(
                            f,
                            self.plane.world(points).reshape(1, -1),
                            fmt="%.6f",
                            delimiter=",",
                        )
            except OSError as e:
                self.error(e)
