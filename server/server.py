import json
import re
from functools import lru_cache
from hashlib import sha256
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory

if __package__:
    from .image_annotations import annotate_jpeg
    from .trash_detect import DetectionError, InvalidImage, detect_trash
else:
    from image_annotations import annotate_jpeg
    from trash_detect import DetectionError, InvalidImage, detect_trash


RESULTS_DIR = Path(__file__).resolve().parent / "results"
MAX_IMAGE_SIZE = 20 * 1024 * 1024
PORT = 8000
MAX_SORT_SESSIONS = 4
MAX_SESSION_FRAMES = 32


class SortSessionFull(ValueError):
    pass


@lru_cache(maxsize=1)
def analyze_capture(capture_id, image, reach_polygon):
    # A retry of the same capture can reuse the latest successful analysis.
    return detect_trash(image, [list(point) for point in reach_polygon] or None)


@lru_cache(maxsize=MAX_SORT_SESSIONS)
def sort_session(session_id):
    return [], {}


def analyze_session_frame(session_id, capture_id, image, reach_polygon):
    history, captures = sort_session(session_id)
    capture = capture_id, sha256(image).digest()
    if capture not in captures:
        if len(captures) >= MAX_SESSION_FRAMES:
            raise SortSessionFull("Sort session has reached its frame limit")
        captures[capture] = detect_trash(
            image, [list(point) for point in reach_polygon] or None, history=history)
    return captures[capture]


def read_reach_polygon(header):
    if header is None:
        return ()
    if len(header) > 1024:
        raise ValueError('Image reach polygon is too large')
    polygon = json.loads(header)
    if (not isinstance(polygon, list) or not 3 <= len(polygon) <= 20
            or any(not isinstance(point, list) or len(point) != 2
                   or any(type(value) is not int or not 0 <= value <= 65535 for value in point)
                   for point in polygon)):
        raise ValueError('Expected an image reach polygon with integer pixel coordinates')
    return tuple(tuple(point) for point in polygon)


def save_image(destination, image):
    with TemporaryDirectory(dir=destination.parent) as staging:
        temp_path = Path(staging) / destination.name
        temp_path.write_bytes(image)
        temp_path.replace(destination)


class ImageReceiver(BaseHTTPRequestHandler):
    timeout = 15

    def do_PUT(self):
        match = re.fullmatch(r"/images/([a-zA-Z0-9_-]{1,80})", self.path)
        if not match:
            self.send_error(404, "Use /images/<capture_id>")
            return

        if self.headers.get_content_type() != "image/jpeg":
            self.send_error(415, "Expected image/jpeg")
            return

        session_id = self.headers.get("X-Sort-Session")
        if session_id is not None and not re.fullmatch(r"[0-9a-f]{32}", session_id):
            self.send_error(400, "Invalid sort session ID")
            return

        try:
            reach_polygon = read_reach_polygon(self.headers.get('X-Reach-Polygon'))
        except ValueError:
            self.send_error(400, 'Invalid image reach polygon')
            return

        try:
            size = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            size = 0
        if size <= 0:
            self.send_error(400, "Expected a positive Content-Length")
            return
        if size > MAX_IMAGE_SIZE:
            self.send_error(413, "Image exceeds 20 MiB")
            return

        image = self.rfile.read(size)
        if len(image) != size:
            self.send_error(400, "Incomplete upload")
            return

        capture_id = match.group(1)
        destination = RESULTS_DIR / f"{capture_id}.jpg"
        try:
            if destination.exists():
                if destination.read_bytes() != image:
                    self.send_error(409, "Capture ID already has a different image")
                    return
            else:
                save_image(destination, image)
        except OSError:
            self.send_error(500, "Could not save image")
            return

        try:
            if session_id is None:
                items = analyze_capture(capture_id, image, reach_polygon)
            else:
                items = analyze_session_frame(session_id, capture_id, image, reach_polygon)
        except SortSessionFull as error:
            self.send_error(409, str(error))
            return
        except InvalidImage:
            self.send_error(422, "Saved image could not be decoded as a JPEG")
            return
        except DetectionError as error:
            self.log_error("Detection failed for %s: %s", capture_id, error)
            self.send_error(502, "Image saved but trash detection failed")
            return

        try:
            save_image(RESULTS_DIR / f"{capture_id}.annotated.jpg", annotate_jpeg(image, items))
        except OSError:
            self.send_error(500, "Original image saved but could not save its annotations")
            return

        detections = [item.model_dump(mode="json") for item in items]
        payload = {
            "capture_id": capture_id,
            "items": detections,
            "item": detections[0] if detections else None,
        }
        if session_id is not None:
            payload["session_id"] = session_id
        response = json.dumps(payload, allow_nan=False).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(response)))
        self.end_headers()
        self.wfile.write(response)


if __name__ == "__main__":
    RESULTS_DIR.mkdir(exist_ok=True)
    with HTTPServer(("0.0.0.0", PORT), ImageReceiver) as server:
        print(f"Listening on port {PORT}. Saving images to {RESULTS_DIR}", flush=True)
        server.serve_forever()
