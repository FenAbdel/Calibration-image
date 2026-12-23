import os
from io import BytesIO

os.environ["QT_QPA_PLATFORM"] = "offscreen"
from pathlib import Path

import cv2
import numpy as np
import pytest
from PySide6.QtGui import QFont, QFontDatabase
from PySide6.QtWidgets import QApplication

from src.calibra import core
from src.calibra.app import Window
from src.calibra.phone import capture_app


def test_time_and_direction():
    for offset in (0, 30):
        length, speed, acc = core.motion(
            np.array([[0, 0], [1, 0], [1, 1]]), np.array([0, 15, 30]) / 30 + offset
        )
        assert length == 2 and np.allclose(speed, [2, 2])
        assert acc == pytest.approx(4 * np.sqrt(2))
    with pytest.raises(ValueError):
        core.motion(np.zeros((3, 2)), [0, 0, 1])


def test_difference():
    images = []
    for x in [30, 60, 90]:
        img = np.zeros((100, 120, 3), np.uint8)
        cv2.circle(img, (x, 40), 10, (255, 255, 255), -1)
        images.append(img)
    assert np.allclose(core.suggest(images, 30), [[30, 40], [60, 40], [90, 40]])


def test_phone(tmp_path):
    paths = []
    client = capture_app("pair", False, paths, tmp_path).test_client()
    assert client.get("/").status_code == 404
    assert client.get("/pair").status_code == 200
    _, image = cv2.imencode(".jpg", np.zeros((32, 32, 3), np.uint8))
    assert (
        client.post(
            "/pair", data={"media": (BytesIO(image.tobytes()), "image.jpg")}
        ).status_code
        == 200
    )
    assert Path(paths[0]).exists()


def make_inputs(folder):
    """Render a 9 by 6 inner-corner board and a short moving-dot video."""
    board = (np.indices((7, 10)).sum(axis=0) % 2 * 255).astype(np.uint8)
    board = cv2.resize(board, (400, 280), interpolation=cv2.INTER_NEAREST)
    src = np.float32([[0, 0], [399, 0], [399, 279], [0, 279]])
    for i, tilt in enumerate((-40, 0, 40)):
        dst = np.float32(
            [[120, 100 + tilt], [520, 100], [520 - tilt, 380], [120, 380 - tilt]]
        )
        frame = cv2.warpPerspective(
            board, cv2.getPerspectiveTransform(src, dst), (640, 480), borderValue=200
        )
        assert cv2.imwrite(str(folder / f"board{i}.jpg"), frame)
    writer = cv2.VideoWriter(
        str(folder / "motion.avi"), cv2.VideoWriter_fourcc(*"MJPG"), 10, (640, 480)
    )
    assert writer.isOpened()
    for i in range(9):
        frame = np.zeros((480, 640, 3), np.uint8)
        cv2.circle(frame, (200 + 5 * i, 240), 12, (255, 255, 255), -1)
        writer.write(frame)
    writer.release()


def test_workflow(tmp_path, monkeypatch):
    app = QApplication.instance() or QApplication([])
    for font in Path("C:/Windows/Fonts").glob("segoeui*.ttf"):
        QFontDatabase.addApplicationFont(str(font))
    app.setFont(QFont("Segoe UI", 10))
    monkeypatch.setattr(core, "DATA", tmp_path)
    monkeypatch.setattr(core, "LOCAL", tmp_path / "profiles.json")
    w = Window()
    w.show()

    def snap(name):
        app.processEvents()
        if os.getenv("PREVIEW"):
            w.grab().save(str(Path(os.environ["PREVIEW"]) / (name + ".png")))

    assert core.profiles() == {}
    assert w.camera.currentText() == "New camera"
    folder = tmp_path
    make_inputs(folder)
    snap("initial")
    w.cal.add([str(p) for p in folder.glob("*.jpg")])
    assert w.cal.worker.wait(30000)
    snap("calibration")
    assert len(w.cal.valid) == 3
    w.cal.name.setText("test")
    w.cal.run()
    assert core.profiles()["test"]["rms"] > 0
    assert w.camera.currentData() == "test"
    w.show_page(1)
    w.lens.setChecked(False)
    app.processEvents()
    w.coords.load(next(folder.glob("*.jpg")), True)
    p = w.coords.plane.pixels([[0, 0], [30, 0]])
    for point in p:
        w.coords.pick(*point)
    assert "30.00" in w.coords.result.text()
    snap("coordinates")
    w.show_page(2)
    app.processEvents()
    v = w.video
    v.load(folder / "motion.avi")
    assert len(v.frames) == 3
    for i in range(3):
        v.select(i)
        v.pick(200 + 20 * i, 240)
    assert v.run_button.isEnabled()
    v.analyze()
    assert "Acceleration" in v.results.text()
    snap("experiment")
    w.close()
