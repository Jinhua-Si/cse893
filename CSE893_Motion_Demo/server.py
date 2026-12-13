"""Serve the demonstration and classify local phyphox uploads."""
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
import json
from pathlib import Path
from threading import Lock
from urllib.parse import parse_qs, urlsplit
from zipfile import BadZipFile, ZipFile

import pandas as pd

from recordings import FRAME_COLUMNS, MODEL_DIR, MODEL_NAMES, analyze

ROOT = Path(__file__).resolve().parent
LIMIT = 8_000_000
MAX_ROWS = 90_000
INFERENCE = Lock()
STATIC = {
    "/": ("index.html", "text/html"),
    "/index.html": ("index.html", "text/html"),
    "/assets/style.css": ("assets/style.css", "text/css"),
    "/assets/dashboard.js": ("assets/dashboard.js", "text/javascript"),
    "/assets/examples.js": ("assets/examples.js", "text/javascript"),
}


def read_recording(data, filename):
    suffix = Path(filename).suffix.lower()
    if suffix == ".zip":
        with ZipFile(BytesIO(data)) as archive:
            csvs = [f for f in archive.infolist() if f.filename.lower().endswith(".csv")
                    and not {"__macosx", "meta"} & set(f.filename.lower().split("/"))]
            raw = [f for f in csvs if Path(f.filename).stem.lower() == "raw data"]
            choices = raw or csvs
            if len(choices) != 1 or choices[0].file_size > LIMIT:
                raise ValueError("The ZIP needs one raw acceleration CSV, up to 8 MB.")
            with archive.open(choices[0]) as entry:
                data = entry.read(LIMIT + 1)
    elif suffix != ".csv":
        raise ValueError("Choose a phyphox CSV or ZIP.")
    if len(data) > LIMIT:
        raise ValueError("The CSV exceeds 8 MB.")
    frame = pd.read_csv(BytesIO(data), sep=None, engine="python", encoding="utf-8-sig",
                        nrows=MAX_ROWS + 1)
    if len(frame) > MAX_ROWS:
        raise ValueError("Choose a shorter recording (up to 90,000 samples).")
    if frame.shape[1] < 4:
        raise ValueError("Expected four columns: time in seconds and x, y, z in m/s².")
    frame = frame.iloc[:, :4].apply(pd.to_numeric, errors="raise")
    frame.columns = FRAME_COLUMNS
    if len(frame) and frame.iloc[-1, 0] - frame.iloc[0, 0] > 1_800:
        raise ValueError("Choose a recording shorter than 30 minutes.")
    return frame


class Handler(BaseHTTPRequestHandler):
    def send(self, status, data, mime):
        self.send_response(status)
        self.send_header("Content-Type", f"{mime}; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(data)

    def send_json(self, status, data):
        self.send(status, json.dumps(data, allow_nan=False).encode(), "application/json")

    def do_GET(self):
        path = urlsplit(self.path).path
        if path == "/api/health":
            self.send_json(200, {"available": True})
        elif path in STATIC:
            relative, mime = STATIC[path]
            self.send(200, (ROOT / relative).read_bytes(), mime)
        else:
            self.send_error(404)

    def do_POST(self):
        request = urlsplit(self.path)
        if request.path != "/api/analyze":
            self.send_error(404)
            return
        origin = self.headers.get("Origin")
        if origin and urlsplit(origin).netloc != self.headers.get("Host"):
            self.send_json(403, {"error": "Open the local demo page to submit your recording."})
            return
        query = parse_qs(request.query)
        name = query.get("model", [""])[0]
        if name not in MODEL_NAMES:
            self.send_json(400, {"error": "Choose an available model."})
            return
        if not (MODEL_DIR / f"{name}.joblib").is_file():
            self.send_json(503, {"error": "Train the selected model using the repository README before uploading."})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= LIMIT:
                self.send_json(413, {"error": "Choose a nonempty CSV or ZIP up to 8 MB."})
                return
            frame = read_recording(self.rfile.read(length), query.get("name", [""])[0])
            with INFERENCE:
                result = analyze(frame, name, min_hz=15)
            self.send_json(200, result)
        except (ValueError, UnicodeError, BadZipFile, RuntimeError, NotImplementedError) as error:
            self.send_json(400, {"error": str(error)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8766)
    options = parser.parse_args()
    with ThreadingHTTPServer(("127.0.0.1", options.port), Handler) as server:
        print(f"Motion Demo is ready at http://127.0.0.1:{options.port}/", flush=True)
        server.serve_forever()
