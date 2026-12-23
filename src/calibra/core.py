"""Measurements use undistorted pixels, millimetres and seconds."""

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

DATA = Path(__file__).resolve().parents[2] / "data"
LOCAL = DATA / "profiles.json"


def profiles():
    result = {}
    for file in (DATA / "calibration_db.json", LOCAL):
        if file.exists():
            result.update(json.loads(file.read_text(encoding="utf-8-sig")))
    return result


def save(name, profile):
    items = json.loads(LOCAL.read_text()) if LOCAL.exists() else {}
    items[name] = profile
    temp = LOCAL.with_suffix(".tmp")
    temp.write_text(json.dumps(items, indent=2, allow_nan=False))
    temp.replace(LOCAL)


def read(path):
    img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Cannot read {Path(path).name}")
    return img


def detect(image, pattern):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    ok, points = cv2.findChessboardCorners(gray, tuple(pattern))
    if not ok:
        return None
    return cv2.cornerSubPix(gray, points, (5, 5), (-1, -1), (3, 30, 0.001)).reshape(
        -1, 2
    )


def grid(pattern, square):
    return np.indices(pattern).T.reshape(-1, 2).astype(np.float32) * square


def calibrate(corners, size, pattern, square):
    if len(corners) < 3:
        raise ValueError("Use at least three different checkerboard views.")
    xy = grid(pattern, square)
    obj = np.zeros((len(xy), 3), np.float32)
    obj[:, :2] = xy
    rms, k, d, _, _ = cv2.calibrateCamera(
        [obj] * len(corners), corners, size, None, None
    )
    if not np.isfinite(rms):
        raise ValueError("Calibration failed. Try more varied angles.")
    return {
        "camera_matrix": k.tolist(),
        "dist_coefs": d.tolist(),
        "pattern_size": list(pattern),
        "square_size": square,
        "image_size": list(size),
        "rms": rms,
    }


def correct(img, profile):
    size = img.shape[1::-1]
    if tuple(profile.get("image_size", size)) != size:
        raise ValueError("Resolution or orientation differs from the camera profile.")
    if profile.get("planar_only"):
        return img
    return cv2.undistort(
        img,
        np.array(profile["camera_matrix"], float),
        np.array(profile["dist_coefs"], float),
    )


def project(points, matrix):
    return cv2.perspectiveTransform(
        np.asarray(points, np.float64).reshape(-1, 1, 2), matrix
    ).reshape(-1, 2)


@dataclass
class Plane:
    matrix: np.ndarray
    shape: tuple

    @classmethod
    def from_image(cls, image, profile):
        """Use a corrected reference taken with the same fixed camera."""
        pattern = profile["pattern_size"]
        pixels = detect(image, pattern)
        if pixels is None:
            raise ValueError(
                "Checkerboard missing. Check camera profile and inner corner count."
            )
        matrix, _ = cv2.findHomography(pixels, grid(pattern, profile["square_size"]))
        if matrix is None:
            raise ValueError("Cannot map this plane.")
        return cls(matrix, image.shape[:2])

    def world(self, points):
        return project(points, self.matrix)

    def pixels(self, points):
        return project(points, np.linalg.inv(self.matrix))


def motion(points, times):
    """Three planar positions. Acceleration uses midpoint velocity timestamps."""
    dt = np.diff(times)
    if len(points) != 3 or len(dt) != 2 or not np.isfinite(dt).all() or min(dt) <= 0:
        raise ValueError("Choose three distinct frames in order.")
    delta = np.diff(points, axis=0)
    velocity = delta / dt[:, None]
    return (
        np.linalg.norm(delta, axis=1).sum(),
        np.linalg.norm(velocity, axis=1),
        np.linalg.norm(velocity[1] - velocity[0]) / dt.mean(),
    )


def suggest(frames, threshold):
    """Isolate a moving region by intersecting differences with both other frames."""
    gray = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames]
    centers = []
    for i, img in enumerate(gray):
        a, b = [cv2.absdiff(img, g) for j, g in enumerate(gray) if j != i]
        mask = (cv2.min(a, b) > threshold).astype(np.uint8)
        n, _, stats, xy = cv2.connectedComponentsWithStats(mask)
        largest = 1 + int(stats[1:, 4].argmax()) if n > 1 else None
        centers.append(
            tuple(xy[largest]) if largest and stats[largest, 4] >= 100 else None
        )
    return centers
