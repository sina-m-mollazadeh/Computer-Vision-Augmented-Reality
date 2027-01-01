# CV-AR Phase 1: Marker-Based 3D Die Placement

This project implements the complete offline AR pipeline from the assignment. The supplied input bundle is under `CV-AR-Phase-1-Student-Package/`; the generated artifacts are `src/`, `dashboard/`, `take_01/`, `take_02/`, and `report.pdf`.

## Supplied files

The student package contains all assignment inputs:

- `CV-AR-Phase-1-Student-Package/CV-AR-Phase-1-Assignment-EN.pdf`
- `data/take_01/input.mp4` and `data/take_02/input.mp4`
- matching `calibration.json` files inside both take directories
- `assets/object.json`
- all six face textures under `assets/textures/`

Each source clip is 1280 × 720, 30 fps, and 210 frames. The submission outputs are generated at the project root.

## Setup and run

Python 3.10 or later and `ffmpeg` are required. From this directory:

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt

python src/cvar.py \
  --input CV-AR-Phase-1-Student-Package/data/take_01/input.mp4 \
  --calibration CV-AR-Phase-1-Student-Package/data/take_01/calibration.json \
  --object CV-AR-Phase-1-Student-Package/assets/object.json \
  --output take_01

python src/cvar.py \
  --input CV-AR-Phase-1-Student-Package/data/take_02/input.mp4 \
  --calibration CV-AR-Phase-1-Student-Package/data/take_02/calibration.json \
  --object CV-AR-Phase-1-Student-Package/assets/object.json \
  --output take_02

python src/create_report.py
```

For another clip, provide its matching camera calibration and an object JSON with the marker dictionary/ID, side lengths, and texture mapping. The homography and pose are estimated anew from the marker corners in every valid frame; no image-space homography or pose is embedded in the code. If video dimensions differ from calibration dimensions, the intrinsic matrix is scaled to the video resolution.

## Implementation map

`src/cvar.py` contains the student-written stages:

- `normalized_dlt` estimates the marker plane-to-image homography from that frame's detected marker corners.
- `decompose_planar_homography` and `refine_pose` recover and refine the board-to-camera rotation and translation without a PnP helper.
- `project_points` applies the calibrated pinhole model and distortion coefficients.
- `face_specs` builds the die's faces and texture orientation; `render_die` performs face visibility, ray-plane intersection, bilinear texture lookup, and per-pixel depth compositing.
- `process_take` detects the marker, validates each pose, writes the video and CSV, and leaves invalid frames unchanged.

The canonical marker corners map to `(-s/2,+s/2,0)`, `(+s/2,+s/2,0)`, `(+s/2,-s/2,0)`, and `(-s/2,-s/2,0)` mm. The die base center is `(75,0,0)` mm, its side is 40 mm, and yaw is zero. Face visibility uses the outward normal and camera center in board coordinates. A per-pixel camera ray is intersected with each visible face, then a depth buffer resolves shared edges and any projected overlap.

## Valid frames and outputs

A frame is accepted when exactly one configured marker ID is detected, both homography sign candidates do not put the marker behind the camera, all marker corners have positive camera depth, the refined marker reprojection RMS is at most 3 pixels (configurable with `--max-reprojection-error`), and the projected die points are finite and in front of the camera. Invalid frames are copied without augmentation and have no CSV point rows. Recovery uses the same fixed board-space die target.

When `ffmpeg` with `libx264` is available, the output MP4 is encoded as H.264 for broad browser playback. Each take folder contains:

- `augmented.mp4`: same dimensions, frame order, frame count, and source frame rate as its source.
- `points.csv`: nine rows per valid frame: the base center and all eight vertices, including hidden vertices.
- `run_stats.json`: valid-frame coverage, reprojection summaries, and one recovered pose with projected point coordinates.

CSV coordinates are reported in the original image coordinate system. `in_frame` is based on `0 <= u < width` and `0 <= v < height`; projections outside the image remain finite and are retained.

The generated technical report is `report.pdf`. It includes coverage and reprojection summaries, an augmented example from each take, the pose method and checks, one recovered pose, its projected points, and known limitations.

## Local HTML dashboard

Launch the comparison dashboard from the project root:

```bash
. .venv/bin/activate
python src/dashboard_server.py
```

Open `http://127.0.0.1:8000/`. The built-in selector loads the original input and corresponding augmented output for take 01 or take 02 side by side. The upload form accepts another video, its `calibration.json`, and its `object.json`; custom texture files can be added when their names are not among the bundled textures. After processing, the same players switch to the uploaded source and result, and the dashboard provides pose coverage, reprojection error, and a projected-points CSV download. The server binds to localhost by default.
