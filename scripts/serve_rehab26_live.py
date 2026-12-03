#!/usr/bin/env python3
"""Локальный веб-сервер для оценки полных приседаний с камеры телефона."""

import argparse
import hashlib
import io
import json
import os
import re
import secrets
import shutil
import ssl
import subprocess
import tarfile
import time
from dataclasses import dataclass
from functools import partial
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from ipaddress import IPv4Address
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from urllib.parse import urlsplit

import numpy as np

from predict_rehab26 import load_model, predict_with_model
from rehab26_live import LiveSquatSession


ROOT = Path(__file__).resolve().parents[1]
WEB_DIR = ROOT / "web/live"
MODEL = ROOT / "models/rehab26_baseline/squat_geometry.joblib"
POSE_MODELS = (
    ROOT / "data/raw/mediapipe/pose_landmarker_full.task",
    ROOT / "models/mediapipe/pose_landmarker_full.task",
)
VISION_VERSION = "0.10.21"
VISION_DIR = ROOT / "data/raw/mediapipe/web" / VISION_VERSION
VISION_URL = f"https://registry.npmjs.org/@mediapipe/tasks-vision/-/tasks-vision-{VISION_VERSION}.tgz"
VISION_SHA256 = "343736570f433c0100ffc360dbe70f09cc502a5fc573f5cd95954692edc9cfde"
VISION_ASSETS = {
    "vision_bundle.mjs": "text/javascript; charset=utf-8",
    "wasm/vision_wasm_internal.js": "text/javascript; charset=utf-8",
    "wasm/vision_wasm_internal.wasm": "application/wasm",
    "wasm/vision_wasm_nosimd_internal.js": "text/javascript; charset=utf-8",
    "wasm/vision_wasm_nosimd_internal.wasm": "application/wasm",
}
MAX_BODY_BYTES = 192 * 1024
MAX_FRAMES = 16
MAX_SESSIONS = 16
SESSION_IDLE_SECONDS = 300


@dataclass
class Session:
    detector: LiveSquatSession
    last_used: float
    last_timestamp_ms: float = -1.0


def prepare_web_assets():
    download = subprocess.run(
        ["curl", "--fail", "--silent", "--show-error", "--location", "--max-time", "60", VISION_URL],
        capture_output=True,
    )
    if download.returncode:
        raise ValueError(download.stderr.decode(errors="replace").strip())
    archive = download.stdout
    if hashlib.sha256(archive).hexdigest() != VISION_SHA256:
        raise ValueError("Хеш архива MediaPipe не совпадает с ожидаемым.")
    VISION_DIR.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=VISION_DIR) as temporary, tarfile.open(fileobj=io.BytesIO(archive)) as package:
        for name in VISION_ASSETS:
            path = Path(temporary) / name
            path.parent.mkdir(parents=True, exist_ok=True)
            with package.extractfile(f"package/{name}") as source, path.open("wb") as target:
                shutil.copyfileobj(source, target)
        for name in VISION_ASSETS:
            destination = VISION_DIR / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            (Path(temporary) / name).replace(destination)


def parse_frames(value):
    if not isinstance(value, list) or not 1 <= len(value) <= MAX_FRAMES:
        raise ValueError(f"В запросе должно быть от 1 до {MAX_FRAMES} кадров.")
    frames = []
    previous = -1.0
    for frame in value:
        if not isinstance(frame, dict) or set(frame) != {"timestamp_ms", "world"}:
            raise ValueError("Для каждого кадра нужны timestamp_ms и world.")
        timestamp = frame["timestamp_ms"]
        if type(timestamp) not in (int, float) or not previous < timestamp <= 1e12 or timestamp < 0:
            raise ValueError("Метки времени кадров должны идти по возрастанию.")
        pose = None
        if frame["world"] is not None:
            try:
                pose = np.asarray(frame["world"], dtype=np.float64)
            except (TypeError, ValueError, OverflowError) as error:
                raise ValueError("Ожидаются 33 world-точки с x, y, z и visibility.") from error
            if pose.shape != (33, 4) or not np.isfinite(pose).all():
                raise ValueError("Ожидаются 33 world-точки с x, y, z и visibility.")
            if np.any((pose[:, 3] < 0) | (pose[:, 3] > 1)):
                raise ValueError("Visibility должна быть в диапазоне от 0 до 1.")
        frames.append((float(timestamp), pose))
        previous = timestamp
    return frames


def parse_public_origin(value):
    error = argparse.ArgumentTypeError(
        "Укажите адрес вида https://example.com с необязательным портом. "
        "HTTP допускается для localhost и 127.0.0.1."
    )
    match = re.fullmatch(r"(https?)://([a-z0-9.-]+)(?::([0-9]{1,5}))?/?", value, re.IGNORECASE | re.ASCII)
    if not match:
        raise error
    scheme, hostname, port = match.groups()
    scheme, hostname = scheme.lower(), hostname.lower()
    labels = hostname.split(".")
    if len(hostname) > 253 or not all(re.fullmatch(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?", label) for label in labels):
        raise error
    if labels[-1][0].isdigit():
        try:
            IPv4Address(hostname)
        except ValueError:
            raise error from None
    if scheme == "http" and hostname not in ("127.0.0.1", "localhost"):
        raise error
    origin = f"{scheme}://{hostname}"
    if port is not None:
        port_number = int(port)
        if not 1 <= port_number <= 65535:
            raise error
        if port_number != {"http": 80, "https": 443}[scheme]:
            origin = f"{origin}:{port_number}"
    return origin


class LiveDemoServer(ThreadingHTTPServer):
    def __init__(self, address, model, pose_model, tls=None, *, public_origin=None):
        self.classify = partial(predict_with_model, load_model(model))
        self.sessions: dict[str, Session] = {}
        self.session_lock = Lock()
        self.scheme = "https" if tls else "http"
        self.public_origin = public_origin
        self.assets = {
            "/": (WEB_DIR / "index.html", "text/html; charset=utf-8"),
            "/app.js": (WEB_DIR / "app.js", "text/javascript; charset=utf-8"),
            "/styles.css": (WEB_DIR / "styles.css", "text/css; charset=utf-8"),
            "/assets/pose_landmarker_full.task": (pose_model, "application/octet-stream"),
            **{
                f"/assets/mediapipe/{name}": (VISION_DIR / name, content_type)
                for name, content_type in VISION_ASSETS.items()
            },
        }
        super().__init__(address, LiveDemoHandler)
        if tls:
            self.socket = tls.wrap_socket(self.socket, server_side=True, do_handshake_on_connect=False)

    def new_session(self):
        now = time.monotonic()
        for key in list(self.sessions):
            if now - self.sessions[key].last_used >= SESSION_IDLE_SECONDS:
                del self.sessions[key]
        if len(self.sessions) >= MAX_SESSIONS:
            return None
        key = secrets.token_urlsafe(24)
        session = Session(LiveSquatSession(self.classify), now)
        self.sessions[key] = session
        return {"session_id": key, "status": session.detector.status}


class LiveDemoHandler(BaseHTTPRequestHandler):
    server: LiveDemoServer
    protocol_version = "HTTP/1.1"
    timeout = 8
    disable_nagle_algorithm = True

    def handle_one_request(self):
        # У keep-alive соединения здесь ещё может оставаться строка прошлого запроса.
        self.raw_requestline = b""
        super().handle_one_request()

    def log_error(self, format, *args):
        # Браузер может открыть сокет заранее или оставить его свободным после ответа.
        if not self.raw_requestline and args and isinstance(args[0], TimeoutError):
            return
        super().log_error(format, *args)

    def log_request(self, code="-", size="-"):
        pass

    def reply(self, status, content_type, data, *, cache_control="no-store"):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", cache_control)
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Permissions-Policy", "camera=(self), microphone=()")
        if self.close_connection:
            self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(data)

    def reply_json(self, status, data):
        self.reply(status, "application/json; charset=utf-8", json.dumps(data, ensure_ascii=False).encode())

    def do_GET(self):
        request_path = urlsplit(self.path).path
        asset = self.server.assets.get(request_path)
        if asset is None:
            self.reply_json(HTTPStatus.NOT_FOUND, {"error": "Страница не найдена."})
            return
        path, content_type = asset
        try:
            data = path.read_bytes()
        except OSError:
            self.reply_json(HTTPStatus.NOT_FOUND, {"error": "Файл демо недоступен."})
            return
        caching = "private, max-age=600" if request_path.startswith("/assets/") else "no-store"
        self.reply(HTTPStatus.OK, content_type, data, cache_control=caching)

    def do_POST(self):
        path = urlsplit(self.path).path
        if path not in {"/api/session", "/api/frames", "/api/session/stop"}:
            self.close_connection = True
            self.reply_json(HTTPStatus.NOT_FOUND, {"error": "Запрос не найден."})
            return
        origin = self.headers.get("Origin")
        expected_origin = self.server.public_origin or f'{self.server.scheme}://{self.headers.get("Host", "")}'
        if (origin and origin != expected_origin) or self.headers.get("Sec-Fetch-Site") == "cross-site":
            self.close_connection = True
            self.reply_json(HTTPStatus.FORBIDDEN, {"error": "Откройте страницу демо на этом сервере."})
            return
        if self.headers.get_content_type() != "application/json":
            self.close_connection = True
            self.reply_json(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, {"error": "Ожидается запрос JSON."})
            return
        try:
            length = int(self.headers.get("Content-Length", 0))
            if not 0 < length <= MAX_BODY_BYTES:
                self.close_connection = True
                self.reply_json(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, {"error": "Недопустимый размер запроса."})
                return
            payload = json.loads(self.rfile.read(length))
            if not isinstance(payload, dict):
                raise ValueError("Ожидается объект JSON.")
            status, response = self.process(path, payload)
        except (ValueError, RecursionError) as error:
            self.close_connection = True
            status, response = HTTPStatus.BAD_REQUEST, {
                "error": (
                    "Некорректный JSON."
                    if isinstance(error, (json.JSONDecodeError, UnicodeDecodeError, RecursionError))
                    else str(error)
                )
            }
        self.reply_json(status, response)

    def process(self, path, payload):
        if path == "/api/session":
            with self.server.session_lock:
                new = self.server.new_session()
            if new is None:
                return HTTPStatus.TOO_MANY_REQUESTS, {"error": "Слишком много активных камер."}
            return HTTPStatus.CREATED, new

        key = payload.get("session_id")
        if not isinstance(key, str):
            raise ValueError("Укажите сессию камеры.")
        frames = parse_frames(payload.get("frames")) if path == "/api/frames" else []
        with self.server.session_lock:
            session = self.server.sessions.get(key)
            now = time.monotonic()
            if session is None or now - session.last_used >= SESSION_IDLE_SECONDS:
                self.server.sessions.pop(key, None)
                return HTTPStatus.NOT_FOUND, {"error": "Сессия истекла. Запустите камеру снова."}
            if not frames:
                events = session.detector.finish()
                del self.server.sessions[key]
            else:
                if frames[0][0] <= session.last_timestamp_ms:
                    return HTTPStatus.CONFLICT, {"error": "Эти кадры уже обработаны."}
                events = []
                for timestamp, pose in frames:
                    events.extend(session.detector.push(timestamp, pose))
                    session.last_timestamp_ms = timestamp
                session.last_used = now
            return HTTPStatus.OK, {"status": session.detector.status, "events": events}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument("--pose-model", type=Path)
    parser.add_argument("--prepare-web", action="store_true", help="Скачать закреплённые JS и WASM MediaPipe")
    parser.add_argument("--cert", type=Path, help="Сертификат HTTPS")
    parser.add_argument("--key", type=Path, help="Приватный ключ HTTPS")
    parser.add_argument(
        "--public-origin", type=parse_public_origin,
        default=os.environ.get("REHAB26_PUBLIC_ORIGIN") or None,
        help="Внешний адрес за HTTPS-прокси (или REHAB26_PUBLIC_ORIGIN)",
    )
    args = parser.parse_args()
    if args.prepare_web:
        try:
            prepare_web_assets()
        except (OSError, ValueError, tarfile.TarError) as error:
            parser.exit(1, f"Не удалось подготовить MediaPipe: {error}\n")
        print(f"MediaPipe {VISION_VERSION} загружен в {VISION_DIR.relative_to(ROOT)}.")
        return
    if bool(args.cert) != bool(args.key):
        parser.error("Укажите --cert и --key вместе.")
    if args.host not in ("127.0.0.1", "localhost") and not (args.cert or args.public_origin):
        parser.error("Укажите --cert и --key для прямого HTTPS или --public-origin для HTTPS-прокси.")
    pose_model = args.pose_model or next((path for path in POSE_MODELS if path.is_file()), POSE_MODELS[0])
    for path in (args.model, pose_model, WEB_DIR / "index.html"):
        if not path.is_file():
            parser.error(f"Файл не найден: {path}")
    if not all((VISION_DIR / name).is_file() for name in VISION_ASSETS):
        parser.error("Сначала запустите python scripts/serve_rehab26_live.py --prepare-web.")
    tls = None
    try:
        if args.cert:
            tls = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            tls.load_cert_chain(args.cert, args.key)
        server = LiveDemoServer((args.host, args.port), args.model, pose_model, tls, public_origin=args.public_origin)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Не удалось запустить сервер: {error}\n")
    with server:
        host = args.host if args.host != "0.0.0.0" else "IP-адрес-ноутбука"
        address = server.public_origin or f"{server.scheme}://{host}:{server.server_port}"
        print(f"Демо открывается по адресу {address}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            return


if __name__ == "__main__":
    main()
