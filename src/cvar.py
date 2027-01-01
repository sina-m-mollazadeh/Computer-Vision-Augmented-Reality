#!/usr/bin/env python3
"""Marker based textured die renderer for the CV-AR Phase 1 assignment.

All geometry stages after marker detection are implemented here: normalized
four-point DLT, homography pose decomposition, a small numerical pose
refinement, calibrated projection, face visibility, ray/face intersection,
texture sampling, and z-buffered compositing.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np


MARKER_CORNERS_LOCAL = np.array(
    [
        [-1.0, 1.0, 0.0],  # canonical marker top-left
        [1.0, 1.0, 0.0],
        [1.0, -1.0, 0.0],
        [-1.0, -1.0, 0.0],
    ],
    dtype=np.float64,
)
POINT_NAMES = [
    "Die_Anchor",
    "Die_Bottom_NW",
    "Die_Bottom_NE",
    "Die_Bottom_SE",
    "Die_Bottom_SW",
    "Die_Top_NW",
    "Die_Top_NE",
    "Die_Top_SE",
    "Die_Top_SW",
]


@dataclass
class Camera:
    K: np.ndarray
    distortion: np.ndarray

    def for_resolution(self, width: int, height: int, calibration: dict[str, Any]) -> "Camera":
        source_w = int(calibration.get("width", width))
        source_h = int(calibration.get("height", height))
        if source_w <= 0 or source_h <= 0:
            return self
        sx, sy = width / source_w, height / source_h
        K = self.K.copy()
        K[0, :] *= sx
        K[1, :] *= sy
        K[2, :] = self.K[2, :]
        return Camera(K, self.distortion.copy())


def load_camera(path: Path) -> tuple[Camera, dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    K = np.asarray(data["K"], dtype=np.float64)
    coeffs = np.asarray(data.get("distortion_coefficients", []), dtype=np.float64).reshape(-1)
    if coeffs.size < 5:
        coeffs = np.pad(coeffs, (0, 5 - coeffs.size))
    return Camera(K, coeffs[:5]), data


def distort_normalized(x: np.ndarray, y: np.ndarray, d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    k1, k2, p1, p2, k3 = d[:5]
    r2 = x * x + y * y
    radial = 1.0 + k1 * r2 + k2 * r2 * r2 + k3 * r2 * r2 * r2
    xd = x * radial + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x)
    yd = y * radial + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y
    return xd, yd


def pixels_to_normalized(points: np.ndarray, camera: Camera) -> np.ndarray:
    """Invert K and the first five OpenCV radial/tangential distortion terms."""
    points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    homogeneous = np.column_stack([points, np.ones(len(points))])
    normalized_h = (np.linalg.inv(camera.K) @ homogeneous.T).T
    xd = normalized_h[:, 0] / normalized_h[:, 2]
    yd = normalized_h[:, 1] / normalized_h[:, 2]
    x, y = xd.copy(), yd.copy()
    k1, k2, p1, p2, k3 = camera.distortion[:5]
    for _ in range(12):
        r2 = x * x + y * y
        radial = 1.0 + k1 * r2 + k2 * r2 * r2 + k3 * r2 * r2 * r2
        tx = 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x)
        ty = p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y
        safe = np.where(np.abs(radial) < 1e-12, 1e-12, radial)
        x, y = (xd - tx) / safe, (yd - ty) / safe
    return np.column_stack([x, y])


def normalized_dlt(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Estimate H from 2D correspondences using normalized linear DLT."""
    src = np.asarray(src, dtype=np.float64).reshape(-1, 2)
    dst = np.asarray(dst, dtype=np.float64).reshape(-1, 2)
    if len(src) < 4 or len(src) != len(dst):
        raise ValueError("DLT requires at least four paired points")

    def normalize(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        center = points.mean(axis=0)
        mean_distance = np.linalg.norm(points - center, axis=1).mean()
        if mean_distance < 1e-10:
            raise ValueError("degenerate point set")
        scale = math.sqrt(2.0) / mean_distance
        T = np.array([[scale, 0.0, -scale * center[0]],
                      [0.0, scale, -scale * center[1]],
                      [0.0, 0.0, 1.0]], dtype=np.float64)
        h = np.column_stack([points, np.ones(len(points))])
        q = (T @ h.T).T
        return q[:, :2], T

    s, Ts = normalize(src)
    d, Td = normalize(dst)
    rows = []
    for (x, y), (u, v) in zip(s, d):
        rows.append([-x, -y, -1.0, 0.0, 0.0, 0.0, u * x, u * y, u])
        rows.append([0.0, 0.0, 0.0, -x, -y, -1.0, v * x, v * y, v])
    _, singular, vh = np.linalg.svd(np.asarray(rows, dtype=np.float64), full_matrices=True)
    if singular[-1] < 1e-12:
        raise ValueError("singular homography system")
    Hn = vh[-1].reshape(3, 3)
    H = np.linalg.inv(Td) @ Hn @ Ts
    if abs(H[2, 2]) > 1e-12:
        H /= H[2, 2]
    return H


def apply_homography(H: np.ndarray, points: np.ndarray) -> np.ndarray:
    p = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    q = (H @ np.column_stack([p, np.ones(len(p))]).T).T
    return q[:, :2] / q[:, 2:3]


def orthonormalize(R: np.ndarray) -> np.ndarray:
    u, _, vt = np.linalg.svd(R)
    fix = np.eye(3)
    fix[2, 2] = np.linalg.det(u @ vt)
    return u @ fix @ vt


def project_points(points: np.ndarray, R: np.ndarray, t: np.ndarray, camera: Camera) -> tuple[np.ndarray, np.ndarray]:
    X = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    Xc = (R @ X.T).T + np.asarray(t, dtype=np.float64).reshape(1, 3)
    z = Xc[:, 2]
    safe_z = np.where(np.abs(z) < 1e-12, np.nan, z)
    x, y = Xc[:, 0] / safe_z, Xc[:, 1] / safe_z
    xd, yd = distort_normalized(x, y, camera.distortion)
    p = np.column_stack([xd, yd, np.ones(len(xd))])
    uvh = (camera.K @ p.T).T
    return uvh[:, :2] / uvh[:, 2:3], z


def decompose_planar_homography(H: np.ndarray, camera: Camera, marker_points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Recover a proper board-to-camera pose; select the positive-depth sign."""
    B = np.linalg.inv(camera.K) @ H
    a, b, c = B[:, 0], B[:, 1], B[:, 2]
    scale = 2.0 / (np.linalg.norm(a) + np.linalg.norm(b))
    candidates: list[tuple[np.ndarray, np.ndarray]] = []
    for sign in (1.0, -1.0):
        lam = sign * scale
        r1, r2 = lam * a, lam * b
        raw = np.column_stack([r1, r2, np.cross(r1, r2)])
        R = orthonormalize(raw)
        t = lam * c
        _, depth = project_points(marker_points, R, t, camera)
        if np.all(np.isfinite(depth)) and np.min(depth) > 0.0:
            candidates.append((R, t))
    if not candidates:
        raise ValueError("both homography signs put marker behind camera")
    return candidates[0]


def matrix_to_rotvec(R: np.ndarray) -> np.ndarray:
    cosine = float(np.clip((np.trace(R) - 1.0) * 0.5, -1.0, 1.0))
    theta = math.acos(cosine)
    if theta < 1e-8:
        return np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) * 0.5
    if math.pi - theta < 1e-5:
        vals, vecs = np.linalg.eig(R)
        axis = np.real(vecs[:, np.argmin(np.abs(vals - 1.0))])
        axis /= np.linalg.norm(axis)
        return axis * theta
    axis = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    return axis * (theta / (2.0 * math.sin(theta)))


def rotvec_to_matrix(vector: np.ndarray) -> np.ndarray:
    v = np.asarray(vector, dtype=np.float64).reshape(3)
    theta = np.linalg.norm(v)
    if theta < 1e-10:
        x, y, z = v
        return np.array([[1.0, -z, y], [z, 1.0, -x], [-y, x, 1.0]])
    x, y, z = v / theta
    K = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
    return np.eye(3) + math.sin(theta) * K + (1.0 - math.cos(theta)) * (K @ K)


def refine_pose(R0: np.ndarray, t0: np.ndarray, object_points: np.ndarray,
                image_points: np.ndarray, camera: Camera) -> tuple[np.ndarray, np.ndarray]:
    """Damped Gauss-Newton refinement with numeric Jacobians; no PnP helper."""
    rv = matrix_to_rotvec(R0)
    t = np.asarray(t0, dtype=np.float64).reshape(3).copy()

    def residual(params: np.ndarray) -> np.ndarray:
        R = rotvec_to_matrix(params[:3])
        p, z = project_points(object_points, R, params[3:], camera)
        if not np.all(np.isfinite(p)) or np.any(z <= 0):
            return np.full(image_points.size, 1e6, dtype=np.float64)
        return (p - image_points).reshape(-1)

    params = np.concatenate([rv, t])
    err = residual(params)
    cost = float(err @ err)
    damping = 1e-3
    for _ in range(30):
        J = np.empty((err.size, 6), dtype=np.float64)
        for j in range(6):
            step = 1e-6 if j < 3 else 1e-3
            plus, minus = params.copy(), params.copy()
            plus[j] += step
            minus[j] -= step
            J[:, j] = (residual(plus) - residual(minus)) / (2.0 * step)
        lhs = J.T @ J + damping * np.diag(np.maximum(np.diag(J.T @ J), 1.0))
        rhs = -J.T @ err
        try:
            delta = np.linalg.solve(lhs, rhs)
        except np.linalg.LinAlgError:
            break
        trial = params + delta
        trial_err = residual(trial)
        trial_cost = float(trial_err @ trial_err)
        if trial_cost < cost:
            params, err, cost = trial, trial_err, trial_cost
            damping = max(damping / 3.0, 1e-9)
            if np.linalg.norm(delta) < 1e-8:
                break
        else:
            damping = min(damping * 10.0, 1e9)
    return rotvec_to_matrix(params[:3]), params[3:].copy()


def estimate_pose(observed_corners: np.ndarray, marker_side: float, camera: Camera,
                  max_reprojection_error: float) -> tuple[np.ndarray, np.ndarray, float, np.ndarray]:
    object_points = MARKER_CORNERS_LOCAL * (marker_side / 2.0)
    normalized = pixels_to_normalized(observed_corners, camera)
    H = normalized_dlt(object_points[:, :2], normalized)
    # H maps millimetres to normalized camera coordinates. Decompose against K=I,
    # so the first two homography columns directly encode rotation and scale.
    normalized_camera = Camera(np.eye(3, dtype=np.float64), camera.distortion)
    # Distortion has already been removed from the observations; keep this solve
    # pinhole-only and apply distortion in the final reprojection validation.
    normalized_camera.distortion = np.zeros(5, dtype=np.float64)
    R, t = decompose_planar_homography(H, normalized_camera, object_points)
    R, t = refine_pose(R, t, object_points, observed_corners, camera)
    projected, depth = project_points(object_points, R, t, camera)
    residual = projected - np.asarray(observed_corners, dtype=np.float64).reshape(4, 2)
    corner_errors = np.linalg.norm(residual, axis=1)
    rms = float(np.sqrt(np.mean(np.sum(residual * residual, axis=1))))
    if not np.all(np.isfinite(projected)) or np.min(depth) <= 0.0:
        raise ValueError("pose has non-finite projections or non-positive marker depth")
    if rms > max_reprojection_error or float(np.max(corner_errors)) > max(2.0 * max_reprojection_error, 6.0):
        raise ValueError(f"marker reprojection error too high ({rms:.2f} px RMS)")
    return R, t, rms, corner_errors


def marker_detector(dictionary_name: str):
    aruco = cv2.aruco
    dictionary_id = getattr(aruco, dictionary_name)
    dictionary = aruco.getPredefinedDictionary(dictionary_id)
    if hasattr(aruco, "ArucoDetector"):
        params = aruco.DetectorParameters()
        params.cornerRefinementMethod = aruco.CORNER_REFINE_SUBPIX
        params.cornerRefinementWinSize = 5
        params.cornerRefinementMaxIterations = 50
        params.cornerRefinementMinAccuracy = 0.01
        detector = aruco.ArucoDetector(dictionary, params)
        return lambda gray: detector.detectMarkers(gray)
    params = aruco.DetectorParameters_create()
    params.cornerRefinementMethod = aruco.CORNER_REFINE_SUBPIX
    params.cornerRefinementWinSize = 5
    params.cornerRefinementMaxIterations = 50
    params.cornerRefinementMinAccuracy = 0.01
    return lambda gray: aruco.detectMarkers(gray, dictionary, parameters=params)


def die_points(side: float) -> np.ndarray:
    h = side / 2.0
    anchor = np.array([75.0, 0.0, 0.0])
    corners = [
        anchor,
        anchor + [-h, h, 0.0],
        anchor + [h, h, 0.0],
        anchor + [h, -h, 0.0],
        anchor + [-h, -h, 0.0],
        anchor + [-h, h, side],
        anchor + [h, h, side],
        anchor + [h, -h, side],
        anchor + [-h, -h, side],
    ]
    return np.asarray(corners, dtype=np.float64)


def face_specs(side: float) -> list[dict[str, Any]]:
    h = side / 2.0
    base = np.array([75.0, 0.0, h], dtype=np.float64)
    definitions = [
        ("+Z", np.array([0.0, 0.0, 1.0]), np.array([0.0, 1.0, 0.0])),
        ("+Y", np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0])),
        ("+X", np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0])),
        ("-X", np.array([-1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0])),
        ("-Y", np.array([0.0, -1.0, 0.0]), np.array([0.0, 0.0, 1.0])),
        ("-Z", np.array([0.0, 0.0, -1.0]), np.array([0.0, 1.0, 0.0])),
    ]
    faces = []
    for name, normal, up in definitions:
        center = base + normal * h
        right = np.cross(up, normal)
        right = right / np.linalg.norm(right)
        # Texture TL, TR, BR, BL. The texture's top edge follows `up` exactly.
        corners = np.array([
            center - h * right + h * up,
            center + h * right + h * up,
            center + h * right - h * up,
            center - h * right - h * up,
        ])
        faces.append({"name": name, "normal": normal, "up": up, "right": right,
                      "center": center, "corners": corners})
    return faces


def load_textures(object_json: dict[str, Any], assets_dir: Path) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    result = {}
    for name, entry in object_json["die"]["face_textures"].items():
        path = assets_dir / entry["file"]
        texture = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if texture is None:
            raise FileNotFoundError(f"cannot read texture: {path}")
        turns = int(entry.get("rotate_ccw_quarters", 0)) % 4
        if turns:
            texture = np.rot90(texture, turns).copy()
        rgb_scale = np.asarray(entry.get("rgb_scale", [1.0, 1.0, 1.0]), dtype=np.float32)
        bgr_scale = rgb_scale[::-1]
        texture = np.clip(texture.astype(np.float32) * bgr_scale.reshape(1, 1, 3), 0, 255)
        result[name] = (texture, rgb_scale)
    return result


def browser_compatible_video(path: Path) -> None:
    """Use H.264 in MP4 when the system ffmpeg encoder is available."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return
    converted = path.with_name(path.stem + ".h264.mp4")
    try:
        subprocess.run(
            [ffmpeg, "-y", "-v", "error", "-i", str(path), "-an", "-c:v", "libx264",
             "-preset", "fast", "-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
             str(converted)],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        converted.replace(path)
    except (OSError, subprocess.CalledProcessError):
        converted.unlink(missing_ok=True)


def pixel_ray_grid(x_pixels: np.ndarray, y_pixels: np.ndarray, camera: Camera) -> np.ndarray:
    homogeneous = np.stack([x_pixels, y_pixels, np.ones_like(x_pixels)], axis=0).reshape(3, -1)
    normalized = np.linalg.inv(camera.K) @ homogeneous
    xd = normalized[0] / normalized[2]
    yd = normalized[1] / normalized[2]
    x, y = xd.copy(), yd.copy()
    k1, k2, p1, p2, k3 = camera.distortion[:5]
    for _ in range(8):
        r2 = x * x + y * y
        radial = 1.0 + k1 * r2 + k2 * r2 * r2 + k3 * r2 * r2 * r2
        tx = 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x)
        ty = p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y
        radial = np.where(np.abs(radial) < 1e-12, 1e-12, radial)
        x, y = (xd - tx) / radial, (yd - ty) / radial
    return np.stack([x, y, np.ones_like(x)], axis=1)


def bilinear_sample(texture: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    height, width = texture.shape[:2]
    x = np.clip(x, 0.0, width - 1.0)
    y = np.clip(y, 0.0, height - 1.0)
    x0, y0 = np.floor(x).astype(np.int32), np.floor(y).astype(np.int32)
    x1, y1 = np.minimum(x0 + 1, width - 1), np.minimum(y0 + 1, height - 1)
    dx, dy = (x - x0)[..., None], (y - y0)[..., None]
    a = texture[y0, x0] * (1.0 - dx) + texture[y0, x1] * dx
    b = texture[y1, x0] * (1.0 - dx) + texture[y1, x1] * dx
    return a * (1.0 - dy) + b * dy


def render_die(frame: np.ndarray, R: np.ndarray, t: np.ndarray, camera: Camera,
               faces: list[dict[str, Any]], textures: dict[str, tuple[np.ndarray, np.ndarray]],
               die_side: float) -> np.ndarray:
    height, width = frame.shape[:2]
    output = frame.copy()
    zbuffer = np.full((height, width), np.inf, dtype=np.float32)
    camera_center_board = -R.T @ t
    half = die_side / 2.0
    invK = np.linalg.inv(camera.K)

    for face in faces:
        normal, center = face["normal"], face["center"]
        if float(np.dot(normal, camera_center_board - center)) <= 1e-8:
            continue
        projected, depths = project_points(face["corners"], R, t, camera)
        if np.any(depths <= 1e-6) or not np.all(np.isfinite(projected)):
            continue
        # Distortion bends projected edges slightly; the small pad keeps the
        # boundary pixels inside the ray-intersection test.
        pad = 4
        x0 = max(0, int(math.floor(float(projected[:, 0].min()))) - pad)
        x1 = min(width - 1, int(math.ceil(float(projected[:, 0].max()))) + pad)
        y0 = max(0, int(math.floor(float(projected[:, 1].min()))) - pad)
        y1 = min(height - 1, int(math.ceil(float(projected[:, 1].max()))) + pad)
        if x1 < x0 or y1 < y0:
            continue

        yy, xx = np.mgrid[y0:y1 + 1, x0:x1 + 1].astype(np.float64)
        rays = pixel_ray_grid(xx, yy, camera)
        normal_cam = R @ normal
        center_cam = R @ center + t
        denom = rays @ normal_cam
        numer = float(np.dot(normal_cam, center_cam))
        valid_denom = np.abs(denom) > 1e-10
        distance = np.full(denom.shape, np.inf, dtype=np.float64)
        distance[valid_denom] = numer / denom[valid_denom]
        valid = valid_denom & (distance > 0.0)
        points_cam = rays * distance[:, None]
        points_board = (R.T @ (points_cam - t).T).T
        relative = points_board - center
        local_x = (relative @ face["right"]).reshape(xx.shape)
        local_up = (relative @ face["up"]).reshape(xx.shape)
        distance = distance.reshape(xx.shape)
        valid = valid.reshape(xx.shape)
        valid &= (np.abs(local_x) <= half + 1e-7) & (np.abs(local_up) <= half + 1e-7)

        texture, _ = textures[face["name"]]
        th, tw = texture.shape[:2]
        tex_x = (local_x + half) / die_side * (tw - 1)
        tex_y = (half - local_up) / die_side * (th - 1)
        sampled = bilinear_sample(texture, tex_x, tex_y)
        depth_roi = zbuffer[y0:y1 + 1, x0:x1 + 1]
        nearer = valid & (distance < depth_roi)
        if np.any(nearer):
            depth_roi[nearer] = distance[nearer].astype(np.float32)
            roi = output[y0:y1 + 1, x0:x1 + 1]
            roi[nearer] = np.clip(sampled[nearer], 0, 255).astype(np.uint8)
    return output


def process_take(input_path: Path, calibration_path: Path, object_path: Path, output_dir: Path,
                 max_reprojection_error: float) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    object_json = json.loads(object_path.read_text(encoding="utf-8"))
    marker = object_json["marker"]
    die = object_json["die"]
    marker_side = float(marker["side_mm"])
    die_side = float(die["side_mm"])
    faces = face_specs(die_side)
    textures = load_textures(object_json, object_path.parent)
    camera_orig, calibration = load_camera(calibration_path)
    detector = marker_detector(marker["dictionary"])

    capture = cv2.VideoCapture(str(input_path))
    if not capture.isOpened():
        raise RuntimeError(f"could not open input video: {input_path}")
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    if not math.isfinite(fps) or fps <= 0:
        fps = float(calibration.get("fps", 30.0))
    camera = camera_orig.for_resolution(width, height, calibration)

    video_path = output_dir / "augmented.mp4"
    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    if not writer.isOpened():
        capture.release()
        raise RuntimeError(f"could not open output video writer: {video_path}")
    csv_path = output_dir / "points.csv"
    csv_file = csv_path.open("w", newline="", encoding="utf-8")
    csv_writer = csv.writer(csv_file)
    csv_writer.writerow(["frame_idx", "point_id", "u_px", "v_px", "in_frame"])

    die_model_points = die_points(die_side)
    valid_errors: list[float] = []
    valid_frames = 0
    frame_idx = 0
    sample: dict[str, Any] | None = None
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        corners, ids, _ = detector(gray)
        pose_valid = False
        if ids is not None:
            ids_flat = ids.reshape(-1)
            matches = np.flatnonzero(ids_flat == int(marker["id"]))
            if len(matches) == 1:
                detected = np.asarray(corners[int(matches[0])], dtype=np.float64).reshape(4, 2)
                marker_points = MARKER_CORNERS_LOCAL * (marker_side / 2.0)
                try:
                    R, t, reprojection_rms, corner_errors = estimate_pose(
                        detected, marker_side, camera, max_reprojection_error)
                    augmented = render_die(frame, R, t, camera, faces, textures, die_side)
                    projected, point_depths = project_points(die_model_points, R, t, camera)
                    if np.all(np.isfinite(projected)) and np.all(point_depths > 0.0):
                        pose_valid = True
                except (ValueError, np.linalg.LinAlgError, FloatingPointError):
                    pose_valid = False

        if pose_valid:
            writer.write(augmented)
            valid_frames += 1
            valid_errors.append(reprojection_rms)
            for name, (u, v) in zip(POINT_NAMES, projected):
                in_frame = int(0.0 <= u < width and 0.0 <= v < height)
                csv_writer.writerow([frame_idx, name, f"{u:.6f}", f"{v:.6f}", in_frame])
            if sample is None:
                sample = {
                    "frame_idx": frame_idx,
                    "R": R.tolist(),
                    "t_mm": t.tolist(),
                    "marker_reprojection_rms_px": reprojection_rms,
                    "marker_corner_error_px": corner_errors.tolist(),
                    "projected_points": {name: [float(u), float(v)]
                                         for name, (u, v) in zip(POINT_NAMES, projected)},
                }
        else:
            writer.write(frame)
        frame_idx += 1

    csv_file.close()
    capture.release()
    writer.release()
    browser_compatible_video(video_path)
    if frame_idx == 0:
        raise RuntimeError(f"input video contained no frames: {input_path}")
    stats = {
        "input": str(input_path),
        "frame_count": frame_idx,
        "width": width,
        "height": height,
        "fps": fps,
        "valid_frames": valid_frames,
        "valid_coverage_percent": 100.0 * valid_frames / frame_idx,
        "marker_reprojection_rms_px_mean": float(np.mean(valid_errors)) if valid_errors else None,
        "marker_reprojection_rms_px_median": float(np.median(valid_errors)) if valid_errors else None,
        "marker_reprojection_rms_px_max": float(np.max(valid_errors)) if valid_errors else None,
        "max_reprojection_error_threshold_px": max_reprojection_error,
        "sample_pose": sample,
    }
    (output_dir / "run_stats.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--object", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-reprojection-error", type=float, default=3.0,
                        help="maximum accepted marker RMS reprojection error in pixels (default: 3)")
    args = parser.parse_args()
    stats = process_take(args.input, args.calibration, args.object, args.output,
                         args.max_reprojection_error)
    print(json.dumps({k: v for k, v in stats.items() if k != "sample_pose"}, indent=2))


if __name__ == "__main__":
    main()
