import re
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory


RESULTS_DIR = Path(__file__).resolve().parent / "results"
MAX_IMAGE_SIZE = 20 * 1024 * 1024
PORT = 8000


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
            with TemporaryDirectory(dir=RESULTS_DIR) as staging:
                temp_path = Path(staging) / destination.name
                temp_path.write_bytes(image)
                temp_path.replace(destination)
        except OSError:
            self.send_error(500, "Could not save image")
            return

        response = f"{capture_id}\n".encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.send_header("Content-Length", str(len(response)))
        self.end_headers()
        self.wfile.write(response)


if __name__ == "__main__":
    RESULTS_DIR.mkdir(exist_ok=True)
    with HTTPServer(("0.0.0.0", PORT), ImageReceiver) as server:
        print(f"Listening on port {PORT}. Saving images to {RESULTS_DIR}", flush=True)
        server.serve_forever()
