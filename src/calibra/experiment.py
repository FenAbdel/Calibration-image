import cv2
import numpy as np
from PySide6 import QtWidgets as W
from PySide6.QtCore import QSize, Qt, QTimer
from PySide6.QtGui import QIcon

from . import core
from .phone import receive
from .widgets import Page, button, label, pix, row, spin


class Experiment(Page):
    def __init__(self):
        super().__init__(
            "Select a range. Review each suggested center or click the object in each of the three frames."
        )
        self.cap = None
        self.plane = None
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.advance)
        self.slider = W.QSlider(Qt.Orientation.Horizontal)
        self.slider.valueChanged.connect(self.seek)
        self.play = button("Play", self.toggle, "play")
        self.left.addLayout(row(self.play, self.slider))
        self.tiles = []
        for i in range(3):
            tile = button("", lambda checked=False, j=i: self.select(j))
            tile.setIconSize(QSize(85, 68))
            tile.setCheckable(True)
            self.tiles.append(tile)
        self.left.addLayout(row(*self.tiles))
        self.side.addWidget(label("Video", "head"))
        self.side.addLayout(
            row(
                button("Import video", self.choose, "video"),
                button("Phone capture", self.phone, "mobile-alt"),
            )
        )
        self.meta = label("No video selected")
        self.side.addWidget(self.meta)
        self.side.addWidget(button("Open reference", self.reference, "chess-board"))
        self.status = label("Reference required", "note")
        self.side.addWidget(self.status)
        self.side.addWidget(label("Frame selection", "head"))
        self.start = spin(0, 0, 0)
        self.end = spin(0, 0, 0)
        self.threshold = spin(1, 255, 30)
        for field in [self.start, self.end, self.threshold]:
            field.valueChanged.connect(self.extract)
        self.side.addLayout(row(label("Start"), self.start, label("End"), self.end))
        self.side.addLayout(row(label("Difference threshold"), self.threshold))
        self.duration = label("")
        self.side.addWidget(self.duration)
        self.run_button = button("Run analysis", self.analyze, "play", True)
        self.side.addWidget(self.run_button)
        self.results = label("", "note")
        self.side.addWidget(self.results)
        self.side.addStretch()
        self.view.picked.connect(self.pick)
        self.reset(None)

    def stop(self):
        self.timer.stop()
        self.play.setText("Play")

    def reset(self, profile):
        self.stop()
        if self.cap:
            self.cap.release()
        self.cap = None
        self.profile = profile
        self.plane = None
        self.status.setText("Open a reference or use Coordinates")
        self.meta.setText("No video selected")
        self.view.empty("Import a video to begin")
        self.caption.setText("Preview")
        self.duration.clear()
        for w in [
            self.play,
            self.slider,
            self.start,
            self.end,
            self.run_button,
            *self.tiles,
        ]:
            w.setEnabled(False)
        for tile in self.tiles:
            tile.setIcon(QIcon())
            tile.setText("")
        self.results.hide()

    def reference(self):
        if not self.profile:
            return self.error("Select a saved camera first.")
        path = self.image_path()
        if path:
            try:
                self.set_plane(
                    core.Plane.from_image(
                        core.correct(core.read(path), self.profile), self.profile
                    )
                )
            except (ValueError, OSError, cv2.error) as e:
                self.error(e)

    def set_plane(self, plane):
        self.plane = plane
        self.status.setText("✓ Reference ready · keep camera fixed")
        if self.cap:
            self.extract()

    def choose(self):
        self.stop()
        path, _ = W.QFileDialog.getOpenFileName(
            self,
            "Video",
            str(core.DATA / "images"),
            "Videos (*.mp4 *.avi *.mov *.webm *.mkv)",
        )
        if path:
            self.load(path)

    def phone(self):
        self.stop()
        paths = receive(self, True)
        if paths:
            self.load(paths[-1])

    def load(self, path):
        if not self.profile:
            return self.error("Select a saved camera first.")
        cap = cv2.VideoCapture(str(path))
        fps = cap.get(cv2.CAP_PROP_FPS)
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if not np.isfinite(fps) or fps <= 0 or count < 3:
            cap.release()
            return self.error(
                "Use a readable video with known FPS and at least three frames."
            )
        self.stop()
        if self.cap:
            self.cap.release()
        self.cap = cap
        self.fps = fps
        for field, low, high, value in [
            (self.start, 0, count - 3, 0),
            (self.end, 2, count - 1, count - 1),
            (self.slider, 0, count - 1, 0),
        ]:
            field.blockSignals(True)
            field.setRange(low, high)
            field.setValue(value)
            field.blockSignals(False)
            field.setEnabled(True)
        self.meta.setText(f"{fps:.2f} fps   ·   {count} frames")
        self.play.setEnabled(True)
        self.extract()
        self.view.fit()

    def frame(self, index):
        if int(self.cap.get(cv2.CAP_PROP_POS_FRAMES)) != index:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, img = self.cap.read()
        if not ok:
            raise ValueError(f"Cannot decode frame {index}.")
        t = self.cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
        return core.correct(img, self.profile), t

    def extract(self):
        if not self.cap:
            return
        self.stop()
        self.results.hide()
        self.run_button.setEnabled(False)
        self.frames = []
        self.duration.clear()
        for tile in self.tiles:
            tile.setEnabled(False)
        a, b = self.start.value(), self.end.value()
        self.indices = [a, (a + b) // 2, b]
        if b - a < 2:
            return self.view.empty("Choose at least three frames")
        try:
            frames, times = zip(*(self.frame(i) for i in self.indices))
            self.times = np.array(times)
            if not np.isfinite(self.times).all() or min(np.diff(times)) <= 0:
                self.times = np.array(self.indices) / self.fps
            self.centers = core.suggest(frames, self.threshold.value())
            self.frames = frames
        except (ValueError, cv2.error) as e:
            self.view.empty(str(e)[:65])
            self.play.setEnabled(False)
            return
        self.play.setEnabled(True)
        self.duration.setText(f"Duration    {self.times[2] - self.times[0]:.3f} s")
        for tile, title, index, img in zip(
            self.tiles, ["Start", "Middle", "End"], self.indices, frames
        ):
            tile.setEnabled(True)
            tile.setText(f"{title} · {index}")
            tile.setIcon(QIcon(pix(img)))
        self.select(1)
        self.validate()

    def validate(self):
        ok = self.plane is not None and self.plane.shape == self.frames[0].shape[:2]
        if self.plane:
            self.status.setText(
                "✓ Reference ready" if ok else "Reference size differs from video"
            )
        missing = sum(p is None for p in self.centers)
        self.run_button.setEnabled(ok and not missing)
        self.duration.setText(
            f"{self.times[2] - self.times[0]:.3f} s    ·    {3 - missing}/3 centers selected"
        )

    def select(self, i):
        self.stop()
        self.slider.setValue(self.indices[i])
        self.seek(self.indices[i])

    def seek(self, index):
        if not self.cap or not self.frames:
            return
        self.caption.setText(f"Frame {index}")
        for tile, n in zip(self.tiles, self.indices):
            tile.setChecked(n == index)
        if index in self.indices:
            j = self.indices.index(index)
            img = self.frames[j].copy()
            p = self.centers[j]
            if p is not None:
                cv2.drawMarker(
                    img, tuple(np.rint(p).astype(int)), (255, 235, 0), 0, 36, 4
                )
            else:
                self.caption.setText(f"Frame {index} · click object center")
        else:
            try:
                img, _ = self.frame(index)
            except (ValueError, cv2.error):
                self.stop()
                return self.view.empty("Cannot decode frame")
        self.view.display(img, not self.view.has_image)

    def pick(self, x, y):
        if self.frames and self.slider.value() in self.indices:
            self.stop()
            self.centers[self.indices.index(self.slider.value())] = (x, y)
            self.results.hide()
            self.validate()
            self.seek(self.slider.value())

    def toggle(self):
        if self.timer.isActive():
            return self.stop()
        if self.slider.value() >= self.slider.maximum():
            self.slider.setValue(0)
        self.timer.start(max(1, round(1000 / self.fps)))
        self.play.setText("Pause")

    def advance(self):
        if self.slider.value() >= self.slider.maximum():
            self.stop()
        else:
            self.slider.setValue(self.slider.value() + 1)

    def analyze(self):
        self.stop()
        length, speeds, acc = core.motion(self.plane.world(self.centers), self.times)
        self.results.setText(
            f"Path length   {length:.2f} mm\nSpeed 1   {speeds[0]:.2f} mm/s\nSpeed 2   {speeds[1]:.2f} mm/s\nAcceleration   {acc:.2f} mm/s²"
        )
        self.results.show()
