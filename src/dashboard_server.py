#!/usr/bin/env python3
"""Local web dashboard for built-in examples and custom video processing."""

from __future__ import annotations

import json
import mimetypes
import re
import shutil
import tempfile
import uuid
from email import policy
from email.parser import BytesParser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path, PurePosixPath
from urllib.parse import unquote, urlparse

from cvar import process_take


ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "CV-AR-Phase-1-Student-Package"
BUILTIN_OUTPUTS = {"take_01": ROOT / "take_01", "take_02": ROOT / "take_02"}
BUILTIN_INPUTS = {"take_01": PACKAGE / "data/take_01/input.mp4",
                  "take_02": PACKAGE / "data/take_02/input.mp4"}
JOBS_ROOT = Path(tempfile.gettempdir()) / "cvar_dashboard_jobs"
JOBS_ROOT.mkdir(parents=True, exist_ok=True)
MAX_UPLOAD_BYTES = 1024 * 1024 * 1024
TEXTURE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def json_bytes(data: object) -> bytes:
    return json.dumps(data, ensure_ascii=False).encode("utf-8")


class DashboardHandler(BaseHTTPRequestHandler):
    server_version = "CVAR-Dashboard/1.0"

    def log_message(self, fmt: str, *args) -> None:
        print(f"[{self.log_date_time_string()}] {self.address_string()} {fmt % args}")

    def do_GET(self) -> None:
        path = unquote(urlparse(self.path).path)
        if path == "/" or path == "/index.html":
            self.send_path(ROOT / "dashboard/index.html", "text/html; charset=utf-8")
            return
        if path == "/api/takes":
            self.send_json({take: self.read_stats(take) for take in BUILTIN_OUTPUTS})
            return
        match = re.fullmatch(r"/api/takes/(take_0[12])", path)
        if match:
            stats = self.read_stats(match.group(1))
            if stats is None:
                self.send_json({"error": "Run statistics are missing."}, status=404)
            else:
                self.send_json(stats)
            return
        match = re.fullmatch(r"/media/(take_0[12])/(input\.mp4|augmented\.mp4|points\.csv)", path)
        if match:
            take, name = match.groups()
            if name == "input.mp4":
                file_path = BUILTIN_INPUTS[take]
                content_type = "video/mp4"
            else:
                file_path = BUILTIN_OUTPUTS[take] / name
                content_type = "text/csv; charset=utf-8" if name.endswith(".csv") else "video/mp4"
            self.send_path(file_path, content_type, range_support=name.endswith(".mp4"))
            return
        match = re.fullmatch(r"/jobs/([0-9a-f]{32})/(input\.(?:mp4|mov|avi|mkv|m4v|mpeg|mpg|webm)|augmented\.mp4|points\.csv)", path)
        if match:
            job_id, name = match.groups()
            file_path = JOBS_ROOT / job_id / name
            content_type = "text/csv; charset=utf-8" if name.endswith(".csv") else (mimetypes.guess_type(name)[0] or "video/mp4")
            self.send_path(file_path, content_type, range_support=name.endswith(".mp4"))
            return
        self.send_error(404, "Not found")

    def do_HEAD(self) -> None:
        path = unquote(urlparse(self.path).path)
        file_path = None
        if path == "/" or path == "/index.html":
            file_path = ROOT / "dashboard/index.html"
        else:
            match = re.fullmatch(r"/media/(take_0[12])/(input\.mp4|augmented\.mp4|points\.csv)", path)
            if match:
                take, name = match.groups()
                file_path = BUILTIN_INPUTS[take] if name == "input.mp4" else BUILTIN_OUTPUTS[take] / name
            match = re.fullmatch(r"/jobs/([0-9a-f]{32})/(input\.(?:mp4|mov|avi|mkv|m4v|mpeg|mpg|webm)|augmented\.mp4|points\.csv)", path)
            if match:
                file_path = JOBS_ROOT / match.group(1) / match.group(2)
        if file_path is None:
            self.send_error(404, "Not found")
            return
        content_type = mimetypes.guess_type(str(file_path))[0] or "application/octet-stream"
        self.send_path(file_path, content_type, head_only=True, range_support=file_path.suffix.lower() == ".mp4")

    def do_POST(self) -> None:
        if urlparse(self.path).path != "/api/process":
            self.send_error(404, "Not found")
            return
        try:
            parts = self.read_multipart()
            video = parts.get("video")
            calibration = parts.get("calibration")
            object_file = parts.get("object")
            if not video or not calibration or not object_file:
                raise ValueError("Choose a video, calibration.json, and object.json.")
            if not video[0] or not calibration[0] or not object_file[0]:
                raise ValueError("One or more required uploads are empty.")
            result = self.process_upload(video, calibration, object_file, parts.get("textures", []))
            self.send_json(result, status=200)
        except ValueError as exc:
            self.send_json({"error": str(exc)}, status=400)
        except Exception as exc:
            self.send_json({"error": f"Processing failed: {exc}"}, status=500)

    def read_multipart(self) -> dict[str, list[tuple[str, bytes]]]:
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            raise ValueError("Invalid upload length.")
        if length <= 0:
            raise ValueError("The upload was empty.")
        if length > MAX_UPLOAD_BYTES:
            raise ValueError("Upload is larger than the 1 GB limit.")
        raw = self.rfile.read(length)
        content_type = self.headers.get("Content-Type", "")
        if "multipart/form-data" not in content_type:
            raise ValueError("Expected a multipart form upload.")
        message = BytesParser(policy=policy.default).parsebytes(
            f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode("ascii") + raw
        )
        if not message.is_multipart():
            raise ValueError("Could not read upload fields.")
        fields: dict[str, list[tuple[str, bytes]]] = {}
        for part in message.iter_parts():
            name = part.get_param("name", header="content-disposition")
            if not name:
                continue
            filename = part.get_filename() or ""
            payload = part.get_payload(decode=True) or b""
            fields.setdefault(name, []).append((filename, payload))
        return fields

    def process_upload(self, video: tuple[str, bytes], calibration: tuple[str, bytes],
                       object_file: tuple[str, bytes], uploaded_textures: list[tuple[str, bytes]]) -> dict:
        try:
            calibration_json = json.loads(calibration[1].decode("utf-8-sig"))
            object_json = json.loads(object_file[1].decode("utf-8-sig"))
            if "K" not in calibration_json or "marker" not in object_json or "die" not in object_json:
                raise ValueError("JSON is missing required calibration or object fields.")
            face_textures = object_json["die"].get("face_textures", {})
            if not face_textures:
                raise ValueError("object.json must define die.face_textures.")
        except (UnicodeDecodeError, json.JSONDecodeError, TypeError) as exc:
            raise ValueError(f"Invalid calibration.json or object.json: {exc}") from exc

        job_id = uuid.uuid4().hex
        job_dir = JOBS_ROOT / job_id
        job_dir.mkdir(parents=True, exist_ok=False)
        suffix = Path(video[0]).suffix.lower()
        if suffix not in {".mp4", ".mov", ".avi", ".mkv", ".m4v", ".mpeg", ".mpg", ".webm"}:
            suffix = ".mp4"
        input_name = f"input{suffix}"
        video_path = job_dir / input_name
        video_path.write_bytes(video[1])
        calibration_path = job_dir / "calibration.json"
        calibration_path.write_bytes(calibration[1])
        object_path = job_dir / "object.json"
        object_path.write_bytes(object_file[1])

        uploaded_by_basename: dict[str, bytes] = {}
        for filename, payload in uploaded_textures:
            basename = Path(filename.replace("\\", "/")).name
            if basename and Path(basename).suffix.lower() in TEXTURE_EXTENSIONS and payload:
                uploaded_by_basename[basename] = payload
        assets_root = PACKAGE / "assets"
        for face, entry in face_textures.items():
            if not isinstance(entry, dict) or not entry.get("file"):
                raise ValueError(f"Texture mapping for face {face} has no file path.")
            relative = PurePosixPath(str(entry["file"]).replace("\\", "/"))
            if relative.is_absolute() or any(piece in {"..", ""} for piece in relative.parts):
                raise ValueError(f"Unsafe texture path in object.json: {entry['file']}")
            target = job_dir.joinpath(*relative.parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            basename = relative.name
            if basename in uploaded_by_basename:
                target.write_bytes(uploaded_by_basename[basename])
            else:
                bundled = assets_root.joinpath(*relative.parts)
                if not bundled.is_file():
                    raise ValueError(f"Texture {basename} was not uploaded and is not one of the bundled textures.")
                shutil.copyfile(bundled, target)

        output_dir = job_dir
        stats = process_take(video_path, calibration_path, object_path, output_dir, 3.0)
        return {
            "job_id": job_id,
            "input_url": f"/jobs/{job_id}/{input_name}",
            "augmented_url": f"/jobs/{job_id}/augmented.mp4",
            "points_url": f"/jobs/{job_id}/points.csv",
            "stats": stats,
        }

    def read_stats(self, take: str):
        path = BUILTIN_OUTPUTS[take] / "run_stats.json"
        if not path.is_file():
            return None
        return json.loads(path.read_text(encoding="utf-8"))

    def send_json(self, data: object, status: int = 200) -> None:
        payload = json_bytes(data)
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(payload)

    def send_path(self, path: Path, content_type: str, head_only: bool = False,
                  range_support: bool = False) -> None:
        if not path.is_file():
            self.send_error(404, "Requested media is not available")
            return
        size = path.stat().st_size
        start, end = 0, size - 1
        status = 200
        range_header = self.headers.get("Range") if range_support else None
        if range_header:
            match = re.fullmatch(r"bytes=(\d*)-(\d*)", range_header.strip())
            if not match:
                self.send_error(416, "Invalid byte range")
                return
            left, right = match.groups()
            if left:
                start = int(left)
                end = int(right) if right else size - 1
            elif right:
                count = int(right)
                start = max(size - count, 0)
            else:
                self.send_error(416, "Invalid byte range")
                return
            if start >= size or end < start:
                self.send_error(416, "Requested range is not satisfiable")
                return
            end = min(end, size - 1)
            status = 206
        length = max(end - start + 1, 0)
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(length))
        self.send_header("Accept-Ranges", "bytes" if range_support else "none")
        self.send_header("Cache-Control", "no-cache" if range_support else "no-store")
        if status == 206:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.end_headers()
        if head_only:
            return
        with path.open("rb") as file:
            file.seek(start)
            remaining = length
            while remaining:
                chunk = file.read(min(1024 * 1024, remaining))
                if not chunk:
                    break
                self.wfile.write(chunk)
                remaining -= len(chunk)


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1", help="bind address (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    server = ThreadingHTTPServer((args.host, args.port), DashboardHandler)
    print(f"Dashboard running at http://{args.host}:{args.port}/ (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping dashboard.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
