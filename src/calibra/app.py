import sys

import qtawesome as qta
from PySide6 import QtWidgets as W

from .calibration import Calibration
from .coordinates import Coordinates
from .core import profiles
from .experiment import Experiment
from .widgets import STYLE, button, label, row


class Window(W.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Calibra · Camera calibration and measurement")
        self.resize(1320, 800)
        self.setStyleSheet(STYLE)
        root = W.QWidget()
        self.setCentralWidget(root)
        layout = W.QHBoxLayout(root)
        layout.setContentsMargins(0, 0, 0, 0)
        nav = W.QWidget()
        nav.setObjectName("nav")
        nav.setFixedWidth(182)
        menu = W.QVBoxLayout(nav)
        menu.setContentsMargins(12, 18, 12, 18)
        logo = W.QLabel()
        logo.setPixmap(qta.icon("fa5s.camera-retro", color="white").pixmap(28, 28))
        menu.addLayout(row(logo, label("Calibra", "brand")))
        layout.addWidget(nav)
        content = W.QVBoxLayout()
        content.setContentsMargins(18, 18, 12, 18)
        content.setSpacing(18)
        layout.addLayout(content, 1)
        self.title = label("Camera calibration", "title")
        self.camera = W.QComboBox()
        self.camera.setMinimumWidth(178)
        self.camera.setMaximumWidth(260)
        self.add_camera = button("New", self.new, "plus")
        self.lens = W.QCheckBox("Lens correction")
        self.lens.setChecked(True)
        self.lens.setToolTip(
            "Turn off for planar mapping only. Changing mode resets measurements and video."
        )
        self.lens.toggled.connect(lambda _: self.change(keep=True))
        content.addLayout(
            row(
                self.title,
                None,
                self.lens,
                label("Camera"),
                self.camera,
                self.add_camera,
            )
        )
        self.stack = W.QStackedWidget()
        content.addWidget(self.stack, 1)
        self.cal = Calibration()
        self.coords = Coordinates()
        self.video = Experiment()
        self.coords.reference.connect(self.video.set_plane)
        self.cal.saved.connect(self.saved)
        self.cal.busy.connect(self.camera.setDisabled)
        self.cal.busy.connect(self.add_camera.setDisabled)
        self.nav = []
        for i, (name, icon, page) in enumerate(
            [
                ("Calibration", "crosshairs", self.cal),
                ("Coordinates", "map-marker-alt", self.coords),
                ("Experiment", "flask", self.video),
            ]
        ):
            b = button(
                "  " + name,
                lambda checked=False, j=i: self.show_page(j),
                icon,
                white=True,
            )
            b.setCheckable(True)
            self.nav.append(b)
            menu.addWidget(b)
            self.stack.addWidget(page)
        menu.addStretch()
        menu.addWidget(button("  Help", self.help, "question-circle", white=True))
        self.camera.addItem("New camera", "")
        for name in profiles():
            self.camera.addItem(name, name)
        self.camera.currentIndexChanged.connect(self.change)
        self.camera.setCurrentIndex(1 if self.camera.count() > 1 else 0)
        self.stack.currentChanged.connect(lambda _: self.video.stop())
        self.show_page(0)

    def help(self):
        W.QMessageBox.information(
            self,
            "Quick guide",
            "1. Select New or choose a saved camera. Import checkerboard photos from several angles.\n\n2. In Coordinates open a reference at the final fixed camera position. Click points on the same plane. Drag to pan and scroll to zoom.\n\n3. Import matching video in Experiment. Click each thumbnail and correct the center before analysis.\n\nChanging camera clears the current measurements.",
        )

    def show_page(self, i):
        self.lens.setVisible(i != 0)
        self.stack.setCurrentIndex(i)
        self.title.setText(
            ["Camera calibration", "Coordinates", "Motion experiment"][i]
        )
        for j, b in enumerate(self.nav):
            b.setChecked(i == j)

    def new(self):
        self.show_page(0)
        self.camera.setCurrentIndex(0)
        self.cal.name.setFocus()

    def saved(self, name):
        self.camera.blockSignals(True)
        if self.camera.findData(name) < 0:
            self.camera.addItem(name, name)
        self.camera.setCurrentIndex(self.camera.findData(name))
        self.camera.blockSignals(False)
        self.change(keep=True)

    def change(self, index=None, keep=False):
        name = self.camera.currentData()
        profile = profiles().get(name)
        if profile and not self.lens.isChecked():
            profile = dict(profile, planar_only=True)
        if not keep:
            self.cal.camera(name, profile)
        self.coords.reset(profile)
        self.video.reset(profile)

    def closeEvent(self, event):
        if self.cal.worker and self.cal.worker.isRunning():
            self.cal.worker.requestInterruption()
            self.cal.worker.wait()
        self.video.reset(None)
        super().closeEvent(event)


def main():
    app = W.QApplication(sys.argv)
    window = Window()
    window.show()
    sys.exit(app.exec())
