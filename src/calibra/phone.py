"""Temporary phone uploads with a unique pairing link per dialog."""

import secrets
import socket
from threading import Thread
from uuid import uuid4

import cv2
import qrcode
from flask import Flask, abort, request
from PySide6 import QtWidgets as W
from PySide6.QtCore import QTimer
from PySide6.QtGui import QPixmap
from werkzeug.serving import WSGIRequestHandler, make_server

from .core import DATA, read


class QuietHandler(WSGIRequestHandler):
    def log_request(self, *args, **kwargs):
        # The URL contains a temporary pairing token.
        pass


def capture_app(token, video, paths, directory):
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 128 * 1024 * 1024

    @app.route("/" + token, methods=["GET", "POST"])
    def upload():
        msg = ""
        kind = "video" if video else "image"
        if request.method == "POST":
            file = request.files["media"]
            suffix = (
                {"video/mp4": ".mp4", "video/quicktime": ".mov", "video/webm": ".webm"}
                if video
                else {"image/jpeg": ".jpg", "image/png": ".png"}
            )
            if file.mimetype not in suffix:
                abort(415)
            directory.mkdir(exist_ok=True, parents=True)
            path = directory / (uuid4().hex + suffix[file.mimetype])
            file.save(path)
            try:
                if video:
                    player = cv2.VideoCapture(str(path))
                    ok, _ = player.read()
                    player.release()
                    if not ok:
                        raise ValueError()
                else:
                    read(path)
            except (ValueError, cv2.error):
                path.unlink(missing_ok=True)
                abort(415)
            paths.append(str(path))
            msg = "Received. You can take another or return to the desktop."
        return f"""<meta name="viewport" content="width=device-width,initial-scale=1">
        <style>body{{font:18px system-ui;margin:8%;color:#14254a}}input,button{{display:block;margin:24px 0;font:inherit;max-width:100%}}button{{background:#1655e8;color:white;border:0;border-radius:8px;padding:14px}}</style>
        <h2>Calibra</h2><p>{msg}</p><form method="post" enctype="multipart/form-data">
        <input type="file" name="media" accept="{kind}/*" capture="environment" required>
        <button>Send {kind}</button></form>"""

    return app


def receive(parent, video):
    paths = []
    token = secrets.token_urlsafe(24)
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.connect(("8.8.8.8", 80))
            host = sock.getsockname()[0]
        server = make_server(
            host,
            0,
            capture_app(token, video, paths, DATA / "captures"),
            ssl_context="adhoc",
            request_handler=QuietHandler,
        )
    except (OSError, SystemExit) as e:
        parent.error(f"Cannot open local phone capture. Check Wi-Fi. {e}")
        return []
    dialog = W.QDialog(parent)
    dialog.setWindowTitle("Phone capture")
    layout = W.QVBoxLayout(dialog)
    layout.addWidget(
        W.QLabel("Scan on the same trusted Wi-Fi. Temporary local certificate.")
    )
    qr = qrcode.QRCode(box_size=6)
    qr.add_data(f"https://{host}:{server.server_port}/{token}")
    preview = W.QLabel()
    preview.setPixmap(
        QPixmap.fromImage(qr.make_image().get_image().convert("RGB").toqimage())
    )
    layout.addWidget(preview)
    count = W.QLabel("Waiting for capture…")
    layout.addWidget(count)
    timer = QTimer(dialog)
    timer.timeout.connect(
        lambda: count.setText(f"{len(paths)} received") if paths else None
    )
    timer.start(500)
    done = W.QPushButton(
        "Close and import latest video" if video else "Close and import photos"
    )
    done.clicked.connect(dialog.accept)
    layout.addWidget(done)
    Thread(target=server.serve_forever, daemon=True).start()
    try:
        dialog.exec()
    finally:
        timer.stop()
        server.shutdown()
        server.server_close()
        dialog.deleteLater()
    return paths
