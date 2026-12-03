"""Flask application for real-time person detection with YOLOv5."""

from __future__ import annotations

import logging
import os
import threading
import time
from typing import Generator

import cv2
import numpy as np
import torch
from dotenv import load_dotenv
from flask import Flask, Response, jsonify, render_template, stream_with_context


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
load_dotenv()

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

CAMERA_1_INDEX = int(os.getenv("CAMERA_1_INDEX", "0"))
CAMERA_2_INDEX = int(os.getenv("CAMERA_2_INDEX", "1"))
FRAME_WIDTH = int(os.getenv("FRAME_WIDTH", "960"))
FRAME_HEIGHT = int(os.getenv("FRAME_HEIGHT", "540"))
CONFIDENCE_THRESHOLD = float(os.getenv("CONFIDENCE_THRESHOLD", "0.45"))
MODEL_NAME = os.getenv("YOLO_MODEL", "yolov5s")
HOST = os.getenv("FLASK_HOST", "127.0.0.1")
PORT = int(os.getenv("FLASK_PORT", "5000"))
DEBUG = os.getenv("FLASK_DEBUG", "false").strip().lower() in {"1", "true", "yes"}

if not 0.0 <= CONFIDENCE_THRESHOLD <= 1.0:
    raise ValueError("CONFIDENCE_THRESHOLD must be between 0.0 and 1.0")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL = None
MODEL_LOCK = threading.Lock()

app = Flask(__name__)


def get_model():
    """Load the YOLOv5 model once and safely share it between camera streams.

    The first call downloads/caches the YOLOv5 repository and pretrained
    weights through torch.hub, so an internet connection is needed initially.
    """
    global MODEL

    if MODEL is None:
        with MODEL_LOCK:
            if MODEL is None:
                logger.info("Loading %s on %s; first load may take a while", MODEL_NAME, DEVICE)
                loaded_model = torch.hub.load(
                    "ultralytics/yolov5",
                    MODEL_NAME,
                    pretrained=True,
                    trust_repo=True,
                )
                loaded_model.to(DEVICE)
                loaded_model.conf = CONFIDENCE_THRESHOLD
                loaded_model.classes = [0]  # COCO class 0 is person.
                loaded_model.eval()
                MODEL = loaded_model
                logger.info("YOLOv5 model loaded successfully")

    return MODEL


def encode_frame(frame: np.ndarray) -> bytes | None:
    """Encode an OpenCV BGR frame as JPEG bytes."""
    success, buffer = cv2.imencode(".jpg", frame)
    if not success:
        logger.warning("Could not encode a video frame as JPEG")
        return None
    return buffer.tobytes()


def make_status_frame(message: str) -> bytes | None:
    """Create a simple frame so camera/model errors are visible in the page."""
    frame = np.zeros((FRAME_HEIGHT, FRAME_WIDTH, 3), dtype=np.uint8)
    cv2.putText(
        frame,
        message,
        (30, FRAME_HEIGHT // 2),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return encode_frame(frame)


def draw_person_detections(frame: np.ndarray, predictions: list) -> np.ndarray:
    """Draw every person detection in-place and return the frame."""
    frame_height, frame_width = frame.shape[:2]

    for prediction in predictions:
        x1, y1, x2, y2, confidence, class_id = prediction
        if int(class_id) != 0 or float(confidence) < CONFIDENCE_THRESHOLD:
            continue

        x1 = max(0, min(int(x1), frame_width - 1))
        y1 = max(0, min(int(y1), frame_height - 1))
        x2 = max(0, min(int(x2), frame_width - 1))
        y2 = max(0, min(int(y2), frame_height - 1))
        if x2 <= x1 or y2 <= y1:
            continue

        color = (0, 220, 100)
        label = f"Person {float(confidence):.0%}"
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        text_y = max(22, y1 - 8)
        cv2.putText(frame, label, (x1, text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

    return frame


def detect_real_time(camera_index: int) -> Generator[bytes, None, None]:
    """Capture frames, run person detection, and yield MJPEG frame chunks."""
    camera = cv2.VideoCapture(camera_index)

    if not camera.isOpened():
        logger.error("Camera index %s could not be opened", camera_index)
        status_jpeg = make_status_frame(
            f"Camera {camera_index} unavailable - check connection/settings"
        )
        if status_jpeg:
            yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + status_jpeg + b"\r\n"
        camera.release()
        return

    camera.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
    previous_frame_time = time.perf_counter()

    try:
        while True:
            success, frame = camera.read()
            if not success:
                logger.warning("Could not read a frame from camera %s", camera_index)
                break

            # Keep the original mirrored-webcam behaviour.
            frame = cv2.flip(frame, 1)
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            try:
                model = get_model()
                # A single shared model is protected because both camera
                # generators may call inference at the same time.
                with MODEL_LOCK:
                    with torch.inference_mode():
                        results = model(rgb_frame, size=640)
                predictions = results.xyxy[0].detach().cpu().tolist()
                draw_person_detections(frame, predictions)
            except Exception:
                logger.exception("Detection failed for camera %s", camera_index)
                status_jpeg = make_status_frame("Model error - check server logs")
                if status_jpeg:
                    yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + status_jpeg + b"\r\n"
                break

            current_frame_time = time.perf_counter()
            elapsed = current_frame_time - previous_frame_time
            previous_frame_time = current_frame_time
            fps = 1.0 / elapsed if elapsed > 0 else 0.0
            cv2.putText(
                frame,
                f"FPS: {fps:.1f}",
                (15, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2,
            )

            jpeg_frame = encode_frame(frame)
            if jpeg_frame is None:
                continue

            yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpeg_frame + b"\r\n"
    finally:
        camera.release()
        logger.info("Released camera %s", camera_index)


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/video1")
def video_feed1():
    return Response(
        stream_with_context(detect_real_time(CAMERA_1_INDEX)),
        mimetype="multipart/x-mixed-replace; boundary=frame",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.route("/video2")
def video_feed2():
    return Response(
        stream_with_context(detect_real_time(CAMERA_2_INDEX)),
        mimetype="multipart/x-mixed-replace; boundary=frame",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.route("/health")
def health():
    """Basic status endpoint; it does not open cameras or load the model."""
    return jsonify(
        {
            "status": "ok",
            "model_loaded": MODEL is not None,
            "device": str(DEVICE),
            "camera_indices": [CAMERA_1_INDEX, CAMERA_2_INDEX],
        }
    )


if __name__ == "__main__":
    # Flask's built-in server is for local development only.
    app.run(host=HOST, port=PORT, debug=DEBUG, threaded=True)
