# Real-Time Human Detection using YOLOv5

A small Flask web application that reads up to two webcam feeds, runs YOLOv5 person detection on each frame, draws bounding boxes, and streams the processed frames to a browser.

> **Scope:** this project performs object detection. It does not perform person identification or persistent multi-object tracking.

## Features

- Live MJPEG video streams from two configurable camera indexes.
- YOLOv5s pretrained model for person detection (COCO class ID `0`).
- Bounding boxes and confidence labels for every detected person in a frame.
- Configurable confidence threshold and camera resolution.
- Uses CUDA when PyTorch detects a compatible NVIDIA GPU; otherwise uses CPU.
- Basic `/health` endpoint to report application/model status.
- Camera/model errors are logged and shown in the relevant video panel.

## Tech stack

- Python 3.10 or 3.11
- Flask
- OpenCV
- PyTorch and YOLOv5
- NumPy
- HTML and CSS

## Project structure

```text
real-time-human-detection-yolov5/
├── detection.py          # Flask routes, camera capture, YOLO inference, MJPEG streaming
├── templates/
│   └── index.html        # Browser dashboard
├── requirements.txt      # Python dependencies
├── .env.example          # Example configuration
├── .gitignore
└── README.md
```

## Setup

### 1. Create and activate a virtual environment

Windows PowerShell:

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

macOS/Linux:

```bash
python3.10 -m venv .venv
source .venv/bin/activate
```

### 2. Install PyTorch for your machine

Install the matching `torch` and `torchvision` build from the official selector: <https://pytorch.org/get-started/locally/>.

For a CPU-only setup, the selector provides the appropriate command. For NVIDIA GPU acceleration, choose the CUDA build compatible with your driver. Do not install an arbitrary CUDA wheel just because the computer has an NVIDIA GPU.

### 3. Install the remaining dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure the application (optional)

Copy `.env.example` to `.env` and edit the values. The application reads environment variables directly; if you use a `.env` file, export its values in your shell or use your preferred environment-variable loader.

Common settings:

| Variable | Default | Purpose |
|---|---:|---|
| `CAMERA_1_INDEX` | `0` | First camera device index |
| `CAMERA_2_INDEX` | `1` | Second camera device index |
| `FRAME_WIDTH` | `960` | Requested camera frame width |
| `FRAME_HEIGHT` | `540` | Requested camera frame height |
| `CONFIDENCE_THRESHOLD` | `0.45` | Minimum person confidence |
| `YOLO_MODEL` | `yolov5s` | YOLOv5 model variant |
| `FLASK_HOST` | `127.0.0.1` | Local server bind address |
| `FLASK_PORT` | `5000` | Local server port |
| `FLASK_DEBUG` | `false` | Enable Flask debug mode for local development only |

### 5. Run

```bash
python detection.py
```

Open <http://127.0.0.1:5000> in your browser. The first video request loads the YOLOv5 repository and pretrained weights through `torch.hub`; this initial load requires an internet connection and may take some time. Later starts can use the local Torch Hub cache.

Check basic application status at <http://127.0.0.1:5000/health>.

## How it works

1. The Flask dashboard requests `/video1` and `/video2`.
2. Each route opens its configured camera through OpenCV.
3. OpenCV reads a frame and converts it from BGR to RGB.
4. YOLOv5 runs inference. The application filters for COCO class `0` (person) and the configured confidence threshold.
5. OpenCV draws a bounding box and confidence label for each detected person.
6. The frame is JPEG-encoded and yielded as part of an MJPEG HTTP response.
7. A shared model lock prevents simultaneous inference calls against the same model instance from the two camera streams.

## Troubleshooting

- **Camera unavailable:** close other applications using the webcam; check camera permissions and update `CAMERA_1_INDEX` / `CAMERA_2_INDEX`.
- **Only one camera exists:** set both indexes to the available camera only if you intentionally want the same device twice, or remove the second feed from the HTML.
- **Slow FPS:** try a smaller frame size or a lighter model variant. CPU inference can be substantially slower than GPU inference.
- **Model download/load error:** check internet access on the first run and inspect the terminal log. YOLOv5 is loaded from the upstream GitHub repository through Torch Hub.
- **PyTorch/CUDA issue:** reinstall the matching PyTorch and torchvision builds using the official PyTorch installation selector.

## Limitations and future improvements

- Detection is performed independently on each frame; no persistent person IDs or tracking algorithm is implemented.
- The shared model lock serializes inference between camera feeds, so two feeds do not run model inference in parallel.
- The Flask development server is intended for local demonstration, not production deployment.
- Future work could add a tracker such as ByteTrack, start/stop controls, detection counts, automated tests, and a production WSGI server.

## Privacy note

Video is processed by the local application and streamed to the browser. Use cameras only where you have permission and follow applicable privacy rules. This demo does not intentionally save video frames to disk.
