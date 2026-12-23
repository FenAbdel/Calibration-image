"""Check the generated practice set through the actual Qt workflow."""

import os

os.environ["QT_QPA_PLATFORM"] = "offscreen"

import numpy as np
from PySide6.QtWidgets import QApplication

from src.calibra import core
from src.calibra.app import Window
from tools.practice import generate


def test_practice(tmp_path, monkeypatch):
    folder = tmp_path / "practice"
    generate(folder)
    monkeypatch.setattr(core, "DATA", tmp_path)
    monkeypatch.setattr(core, "LOCAL", tmp_path / "profiles.json")
    app = QApplication.instance() or QApplication([])
    w = Window()
    w.show()
    try:
        w.cal.add([str(p) for p in sorted((folder / "01_calibration").glob("*.png"))])
        assert w.cal.worker.wait(30000)
        app.processEvents()
        assert len(w.cal.valid) == 12
        w.cal.name.setText("Practice")
        w.cal.run()
        assert core.profiles()["Practice"]["rms"] < 0.25
        w.show_page(1)
        w.coords.load(folder / "02_reference.png", True)
        w.coords.load(folder / "02_distance.png", False)
        w.coords.pick(400, 360)
        w.coords.pick(850, 360)
        print(w.coords.result.text())
        assert abs(np.linalg.norm(w.coords.world[1] - w.coords.world[0]) - 150) < 0.3
        w.show_page(2)
        v = w.video
        diagonal = np.hypot(100, 80)
        for name, expected in {
            "constant": [200, 100, 100, 0],
            "accelerating": [200, 70, 130, 60],
            "arc": [2 * diagonal, diagonal, diagonal, 160],
        }.items():
            v.load(folder / "03_experiments" / (name + ".mp4"))
            assert v.indices == [0, 30, 60]
            assert v.run_button.isEnabled()
            v.analyze()
            print(name, v.results.text())
            values = [float(line.split()[-2]) for line in v.results.text().splitlines()]
            np.testing.assert_allclose(values, expected, atol=0.5)
    finally:
        w.close()
