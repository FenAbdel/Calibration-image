"""Generate independent, deterministic pinhole-camera fixtures for Calibra."""

import csv
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1] / "data/images/practice"
SIZE = (1280, 720)
K = np.array([[1200.0, 0, 640], [0, 1200, 360], [0, 0, 1]])
FPS = 30
# Board-center translation in mm and Rodrigues rotation vector in degrees.
POSES = [
    (-72, -28, 510, 18, 8, -8),
    (68, 22, 510, -15, 15, 7),
    (-20, 36, 535, -24, -10, -4),
    (44, -26, 530, 24, -18, 8),
    (-86, 0, 590, -9, 30, 16),
    (70, -42, 600, 18, -22, -12),
    (0, 0, 460, -12, -12, 0),
    (58, 45, 590, -25, 10, 9),
    (-95, 25, 620, 12, 24, -16),
    (0, -5, 550, 30, 3, 14),
    (0, 0, 490, -8, 26, -4),
    (0, 0, 560, 5, -30, 18),
]
# Position in mm from the first inner corner, with positive y down.
PATHS = {
    "constant": lambda t: (10 + 100 * t, 75),
    "accelerating": lambda t: (10 + 40 * t + 30 * t * t, 75),
    "arc": lambda t: (10 + 100 * t, 120 - 160 * t + 80 * t * t),
}


def board(pose):
    x, y, z, *angles = pose
    r = cv2.Rodrigues(np.deg2rad(angles))[0]
    h = K @ np.column_stack((r[:, :2], [x, y, z]))
    # A 10 x 7 board, with a white margin beyond the outer cells.
    source = np.full((920, 1280), 245, np.uint8)
    for i in range(10):
        for j in range(7):
            if (i + j) % 2 == 0:
                source[40 + j * 120 : 160 + j * 120, 40 + i * 120 : 160 + i * 120] = 18
    mm = np.array([[0.25, 0, -159.875], [0, 0.25, -114.875], [0, 0, 1]])
    large = np.array([[2, 0, 0.5], [0, 2, 0.5], [0, 0, 1]])
    img = cv2.warpPerspective(source, large @ h @ mm, (2560, 1440), borderValue=100)
    return cv2.resize(img, SIZE, interpolation=cv2.INTER_AREA)


def pixel(x, y):
    return round(640 + 3 * (x - 120)), round(360 + 3 * (y - 75))


def stage(title):
    img = np.full((720, 1280, 3), (51, 36, 23), np.uint8)
    for x in range(40, 1280, 60):
        for y in range(0, 720, 60):
            cv2.circle(img, (x, y), 1, (100, 82, 63), -1)
    cv2.putText(
        img,
        "CALIBRA    /    " + title,
        (44, 59),
        0,
        0.8,
        (229, 212, 191),
        2,
        cv2.LINE_AA,
    )
    for i in range(25):
        x, y = pixel(i * 10, 170)
        cv2.line(img, (x, y), (x, y + (17 if i % 5 == 0 else 8)), (195, 170, 135), 2)
        if i % 5 == 0:
            cv2.putText(
                img,
                str(i * 10),
                (x - 10, y + 42),
                0,
                0.55,
                (195, 170, 135),
                1,
                cv2.LINE_AA,
            )
    cv2.putText(img, "mm", (1030, 660), 0, 0.55, (195, 170, 135), 1, cv2.LINE_AA)
    return img


def generate(folder):
    photos = folder / "01_calibration"
    videos = folder / "03_experiments"
    photos.mkdir(parents=True, exist_ok=True)
    videos.mkdir(exist_ok=True)
    for i, pose in enumerate(POSES, 1):
        if not cv2.imwrite(str(photos / f"view_{i:02}.png"), board(pose)):
            raise OSError(photos)
    if not cv2.imwrite(str(folder / "02_reference.png"), board((0, 0, 400, 0, 0, 0))):
        raise OSError(folder)
    img = stage("DISTANCE CHECK")
    for name, x in [("A", 40), ("B", 190)]:
        p = pixel(x, 75)
        cv2.circle(img, p, 25, (195, 220, 10), 3, cv2.LINE_AA)
        cv2.drawMarker(img, p, (255, 255, 255), cv2.MARKER_CROSS, 36, 2)
        cv2.putText(
            img, name, (p[0] - 10, p[1] - 45), 0, 1, (255, 255, 255), 2, cv2.LINE_AA
        )
    if not cv2.imwrite(str(folder / "02_distance.png"), img):
        raise OSError(folder)
    with (folder / "ground_truth.csv").open("w", newline="") as out:
        rows = csv.writer(out)
        rows.writerow(
            ["experiment", "frame", "seconds", "x_mm", "y_mm", "pixel_x", "pixel_y"]
        )
        for name, path in PATHS.items():
            video = cv2.VideoWriter(
                str(videos / f"{name}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), FPS, SIZE
            )
            if not video.isOpened():
                raise RuntimeError("MP4 encoder unavailable")
            base = stage(name.upper() + "    /    30 FPS")
            try:
                for i in range(61):
                    t = i / FPS
                    x, y = path(t)
                    p = pixel(x, y)
                    frame = base.copy()
                    cv2.circle(frame, p, 28, (38, 152, 255), -1, cv2.LINE_AA)
                    cv2.circle(frame, p, 5, (232, 250, 255), -1, cv2.LINE_AA)
                    video.write(frame)
                    rows.writerow([name, i, t, x, y, *p])
            finally:
                video.release()


if __name__ == "__main__":
    generate(ROOT)
