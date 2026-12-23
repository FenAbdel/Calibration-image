# Calibra

Measure distances in a photo and estimate motion in a video with a fixed camera and a printed checkerboard. Calibra uses OpenCV to convert image pixels into millimetres on a flat surface.

**Try it without a camera.** The practice data lets you measure two targets **150 mm apart**, then watch a dot accelerate from one side of the image to the other.

![Calibra measuring 150 mm between targets A and B, with both points listed in millimetres](docs/images/distance.png)

[Run the demo](#run-the-demo) · [Use your own camera](#use-your-own-camera) · [Use the Python functions](#use-the-python-functions)

## Run the demo

On Windows with Python 3.11 installed, open PowerShell in the repository folder and run the entire block.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe tools/practice.py
.\.venv\Scripts\python.exe src/main.py
```

The [practice generator](tools/practice.py) creates all the example files in **`data/images/practice`**. Run it again to replace the generated files. Saved camera profiles stay untouched. For subsequent launches, double-click **Calibra.cmd**.

### 1. Calibrate the practice camera

1. In **Calibration**, set **Inner corners** to **9 × 6** and **Square size** to **30 mm**. The board has 10 × 7 squares. Count the intersections inside the board.
2. Click **Import images** and select all 12 PNGs in `01_calibration`. Check that the cyan dots sit on the intersections.
3. Enter **Practice** under **Save profile as** and click **Calibrate camera**.

![Calibration screen showing cyan corner markers and the saved Practice profile](docs/images/calibration.png)

The example run reported **0.057 px** RMS error. This measures how closely the camera model predicts the detected corners. Check a known distance next to see how the model performs in millimetres.

### 2. Measure the distance between A and B

Open **Coordinates** with **Practice** selected and **Lens correction** enabled. Use the two buttons in this order.

| Button | File | Purpose |
| --- | --- | --- |
| **Open reference** | `02_reference.png` | Establish the origin, axes and scale from the checkerboard. |
| **Open image** | `02_distance.png` | Show the two targets using the same camera position. |

With **Distance** checked, click the center of **A**, then **B**. You should see approximately **150 mm**, as in the first screenshot. Zoom with the wheel and drag to pan. Use **Undo** to retry a click.

**Export CSV** saves the selected points. **Export coordinate matrix** saves one text row per image row, with alternating X and Y values in millimetres for every pixel.

### 3. Measure a moving dot

1. Switch to **Experiment**. The reference carries over from Coordinates. If you restarted Calibra, select **Practice** and reopen `02_reference.png`.
2. Click **Import video** and choose `03_experiments/accelerating.mp4`. Set **Start** to **0**, **End** to **60** and **Difference threshold** to **30**. Calibra selects frame **30** in the middle.
3. Select each thumbnail. If the cyan cross misses the orange dot, click the dot's center in the large preview. Click **Run analysis**.

![Experiment screen showing the moving dot, frames 0, 30 and 60, and measured acceleration of 60.02 millimetres per second squared](docs/images/experiment.png)

At 30 frames per second, each interval lasts one second. The dot travels **70 mm** in the first second and **130 mm** in the next. Its speed increases by **60 mm/s** over one second, giving **60 mm/s²** of acceleration.

Repeat with the other clips using the same settings. Small differences from these ideal values are expected.

| File in `03_experiments` | First speed (mm/s) | Second speed (mm/s) | Acceleration magnitude (mm/s²) |
| --- | ---: | ---: | ---: |
| `constant.mp4` | 100 | 100 | 0 |
| `accelerating.mp4` | 70 | 130 | 60 |
| `arc.mp4` | 128.06 | 128.06 | 160 |

**Why does the arc show acceleration at equal speeds?** The dot changes direction. Calibra compares the two velocity vectors, including their directions. You can inspect the ideal positions and rounded pixel centers for every frame in `ground_truth.csv`.

## Use your own camera

**Calibration describes the lens. The reference describes where the camera is looking.** Save a camera profile once for a given setup, then take a new reference whenever you move the camera.

1. Choose **New**. Import at least three checkerboard photos at different angles and the same resolution. Include views near the image edges. Enter your own inner corner count and measured square size.
2. Fix the camera in its final position. Put the checkerboard flat on the surface you want to measure and take a reference photo.
3. Remove the board and capture your subject. Keep the camera, zoom, lens, resolution and orientation unchanged. Verify a known length before relying on the measurements.

> Only points on the reference plane have the correct scale. A marker on the tabletop and one held above it can appear the same distance apart in pixels while representing different physical distances.

<details>
<summary>Capture photos and videos from a phone</summary>

On the same trusted Wi-Fi network, click **Phone capture** and scan the temporary QR code. Send JPEG or PNG photos, or an MP4, MOV or WebM video supported by OpenCV. Close the dialog once the upload finishes.

The local HTTPS certificate is self-signed. If the phone blocks the page, transfer the files and import them locally. Each request is limited to 128 MiB. Captures are saved in `data/captures` and new profiles in `data/profiles.json`.

</details>

<details>
<summary>Troubleshoot a measurement</summary>

| Symptom | What to check |
| --- | --- |
| No corners detected | Count inner intersections, check that the board is fully visible, then click **Detect corners**. |
| Distance is off by a constant factor | Verify the physical side length of one square in millimetres. |
| Measurements changed after moving the camera | Take a new reference at the final position. Changing the camera profile or lens correction mode clears measurements. |
| Run analysis is disabled | Load a matching reference and select a center for each of the three frames. Changing the frame range or threshold resets the suggested centers. |

The demo uses a simulated pinhole camera with zero lens distortion. For real images, leave lens correction enabled unless you specifically want to work with uncorrected pixels.

The video analysis samples three positions. Path length is the sum of two straight segments, so a curved path can be longer. Acceleration uses the time between the interval midpoints. Calibra falls back to frame numbers and FPS if usable timestamps are unavailable.

</details>

## Use the Python functions

The [measurement module](src/calibra/core.py) also works without opening the desktop app. From the repository root, reproduce the accelerating example with three known positions in millimetres and times in seconds.

```python
import numpy as np
from src.calibra.core import motion

positions = np.array([[10, 75], [80, 75], [210, 75]])
length, speeds, acceleration = motion(positions, [0, 1, 2])

print(length)           # 200.0 mm
print(speeds.tolist())  # [70.0, 130.0] mm/s
print(acceleration)     # 60.0 mm/s²
```

Run the [automated tests](tests), including the [practice workflow](tests/test_practice.py), in the same environment.

```powershell
.\.venv\Scripts\python.exe -m pip install pytest
.\.venv\Scripts\python.exe -m pytest -q
```

<details>
<summary>Legacy Tkinter version</summary>

The original launcher is [src/legacy_main.py](src/legacy_main.py). Use [requirements-legacy.txt](requirements-legacy.txt) in a separate environment. Avoid the legacy phone server because it references credentials tracked in Git. The current PySide6 app uses a temporary certificate.

</details>
