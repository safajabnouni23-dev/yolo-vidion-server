"""Pure Python FastAPI backend for YOLO object detection on Render.com.

Accepts raw JPEG frames over HTTP, runs ONNX Runtime YOLO inference on CPU,
and applies latest-frame-wins backpressure so stale frames are never queued.
"""
from __future__ import annotations

import hmac
import logging
import os
import threading
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import onnxruntime as ort
import requests
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
log = logging.getLogger("detect")

# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
PORT = int(os.environ.get("PORT", 8000))
HOST = "0.0.0.0"
API_KEY = os.environ.get("API_KEY", "secret")

MODEL_DIR = Path(os.environ.get("MODEL_DIR", str(Path(__file__).resolve().parent)))
MODEL_DIR.mkdir(parents=True, exist_ok=True)

INFER_SIZE = 320                       # default YOLO input (w, h)
ORT_THREADS = max(1, min(2, int(os.environ.get("ORT_THREADS", "2"))))
CONF_THRESH = float(os.environ.get("CONF_THRESH", "0.25"))
IOU_THRESH = float(os.environ.get("IOU_THRESH", "0.45"))
MAX_DETECTIONS = int(os.environ.get("MAX_DETECTIONS", "50"))
MAX_BODY_BYTES = 10 * 1024 * 1024      # 10 MB raw JPEG cap
INFER_TIMEOUT = float(os.environ.get("INFER_TIMEOUT", "20"))
DOWNLOAD_TIMEOUT = 120

COCO_NAMES = (
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train",
    "truck", "boat", "traffic light", "fire hydrant", "stop sign",
    "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep",
    "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
    "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard",
    "sports ball", "kite", "baseball bat", "baseball glove", "skateboard",
    "surfboard", "tennis racket", "bottle", "wine glass", "cup", "fork",
    "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair",
    "couch", "potted plant", "bed", "dining table", "toilet", "tv",
    "laptop", "mouse", "remote", "keyboard", "cell phone", "microwave",
    "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase",
    "scissors", "teddy bear", "hair drier", "toothbrush",
)

# Local name -> ordered list of download URLs. The first URL is a verified
# 320x320 YOLOv8n export; the others are fallbacks (adapted to their own
# static/dynamic input size when loaded).
MODEL_SOURCES: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "yolov8n.onnx",
        (
            "https://raw.githubusercontent.com/KaviBharathi123S/Lit-Internship/main/models/yolov8n_320.onnx",
            "https://raw.githubusercontent.com/yoobright/yolo-onnx/master/yolov8n.onnx",
        ),
    ),
    (
        "yolo11n.onnx",
        (
            "https://huggingface.co/unileon-robotics/YOLO11-ONNX/resolve/main/yolo11n.onnx",
            "https://huggingface.co/deepghs/yolos/resolve/main/yolo11n/model.onnx",
        ),
    ),
)


# --------------------------------------------------------------------------- #
# Model acquisition
# --------------------------------------------------------------------------- #
def find_local_model() -> Path | None:
    """Prefer a user-supplied yolo11n.onnx or yolov8n.onnx in MODEL_DIR."""
    for name in ("yolo11n.onnx", "yolov8n.onnx"):
        candidate = MODEL_DIR / name
        if candidate.is_file() and candidate.stat().st_size > 100_000:
            return candidate
    for candidate in sorted(MODEL_DIR.glob("*.onnx")):
        if candidate.stat().st_size > 100_000:
            return candidate
    return None


def _download(url: str, dest: Path) -> None:
    tmp = dest.with_name(dest.name + ".part")
    log.info("Downloading ONNX model from %s", url)
    try:
        with requests.get(url, stream=True, timeout=(10, DOWNLOAD_TIMEOUT)) as resp:
            resp.raise_for_status()
            with tmp.open("wb") as fh:
                for chunk in resp.iter_content(chunk_size=1 << 18):
                    if chunk:
                        fh.write(chunk)
        if tmp.stat().st_size < 100_000:
            raise RuntimeError("downloaded file is too small to be an ONNX model")
        tmp.replace(dest)
        log.info("Saved model to %s (%d bytes)", dest, dest.stat().st_size)
    finally:
        tmp.unlink(missing_ok=True)


def ensure_model() -> Path | None:
    """Return an existing ONNX model or download one on startup."""
    existing = find_local_model()
    if existing is not None:
        log.info("Using existing model %s", existing)
        return existing
    for filename, urls in MODEL_SOURCES:
        dest = MODEL_DIR / filename
        for url in urls:
            try:
                _download(url, dest)
                return dest
            except Exception as exc:  # noqa: BLE001 - try next mirror
                log.warning("Model download failed (%s): %s", url, exc)
                dest.unlink(missing_ok=True)
    log.error("Could not download any ONNX model; /detect will report skip=true")
    return None


# --------------------------------------------------------------------------- #
# Detection engine (single-slot latest-frame-wins)
# --------------------------------------------------------------------------- #
@dataclass
class _Job:
    seq: int
    frame: np.ndarray
    event: threading.Event
    result: dict[str, Any] | None = None


def letterbox(frame: np.ndarray, size: tuple[int, int]) -> tuple[np.ndarray, float, int, int]:
    """Resize with preserved aspect ratio and pad to (w, h) with 114 gray."""
    tw, th = size
    h, w = frame.shape[:2]
    scale = min(tw / w, th / h)
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    resized = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((th, tw, 3), 114, dtype=np.uint8)
    x0, y0 = (tw - nw) // 2, (th - nh) // 2
    canvas[y0:y0 + nh, x0:x0 + nw] = resized
    return canvas, scale, x0, y0


def select_target(detections: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Choose a normalized head box for aiming/tracking.

    Uses an explicit 'head'/'face' class when the model provides one; otherwise
    derives an approximate head box from the highest-confidence 'person' box.
    """
    if not detections:
        return None
    heads = [d for d in detections if d["label"].lower() in ("head", "face")]
    if heads:
        return dict(max(heads, key=lambda d: d["conf"]))

    people = [d for d in detections if d["label"].lower() == "person"]
    if not people:
        return None
    person = max(people, key=lambda d: d["conf"])
    head_h = float(np.clip(person["h"] * 0.20, 0.01, 0.5))
    head_w = float(np.clip(head_h * 0.8, 0.01, 0.5))
    cx = float(np.clip(person["cx"], head_w / 2, 1.0 - head_w / 2))
    cy = float(np.clip(person["cy"] - person["h"] * 0.38, head_h / 2, 1.0 - head_h / 2))
    return {
        "cx": round(cx, 5),
        "cy": round(cy, 5),
        "w": round(head_w, 5),
        "h": round(head_h, 5),
        "label": "head",
        "conf": person["conf"],
    }


class Detector:
    """Runs YOLO ONNX inference on one worker thread with a 1-frame mailbox."""

    def __init__(self, model_path: Path | None) -> None:
        self.session: ort.InferenceSession | None = None
        self.input_name: str = "images"
        self.output_name: str = "output0"
        self.input_size: tuple[int, int] = (INFER_SIZE, INFER_SIZE)
        self.input_float: bool = True
        self.has_objectness: bool = False
        self.names: tuple[str, ...] = COCO_NAMES

        self._cond = threading.Condition()
        self._slot: _Job | None = None
        self._seq = 0
        self._dropped = 0
        self._fps = 0.0
        self._last_done = 0.0
        self._stop = False

        if model_path is not None:
            self._load(model_path)
        self._thread = threading.Thread(target=self._loop, name="yolo-infer", daemon=True)
        self._thread.start()

    def _load(self, path: Path) -> None:
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = ORT_THREADS
        opts.inter_op_num_threads = 1
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(
            str(path), sess_options=opts, providers=["CPUExecutionProvider"]
        )
        inp = self.session.get_inputs()[0]
        out = self.session.get_outputs()[0]
        self.input_name = inp.name
        self.output_name = out.name
        self.input_float = "float" in inp.type.lower()

        shape = inp.shape
        if (
            len(shape) == 4
            and isinstance(shape[2], int)
            and isinstance(shape[3], int)
            and shape[2] > 0
            and shape[3] > 0
        ):
            self.input_size = (int(shape[3]), int(shape[2]))  # (w, h)
        else:
            self.input_size = (INFER_SIZE, INFER_SIZE)

        # YOLOv8/11 export (1, 84, N) = 4 box + 80 classes; YOLOv5 (1, 85, N)
        # adds an objectness score between the box and the class scores.
        dim = out.shape[1] if len(out.shape) == 3 and isinstance(out.shape[1], int) else 84
        if dim == 85:
            self.has_objectness, num_classes = True, len(COCO_NAMES)
        elif dim == 84:
            self.has_objectness, num_classes = False, len(COCO_NAMES)
        elif dim == 6:
            self.has_objectness, num_classes = True, 1
        else:
            self.has_objectness, num_classes = False, max(1, dim - 4)
        if num_classes < len(COCO_NAMES):
            self.names = COCO_NAMES[:num_classes]
        log.info(
            "Loaded %s | input=%s (%s) | output=%s | threads=%d",
            path, self.input_size, inp.type, out.shape, ORT_THREADS,
        )

    def _label(self, class_id: int) -> str:
        if 0 <= class_id < len(self.names):
            return self.names[class_id]
        return f"class_{class_id}"

    def _skip(self, frame: np.ndarray, reason: str) -> dict[str, Any]:
        return {
            "skip": True,
            "reason": reason,
            "fps": round(self._fps, 2),
            "inference_ms": 0.0,
            "frame_w": int(frame.shape[1]),
            "frame_h": int(frame.shape[0]),
            "detections": [],
            "target": None,
        }

    def _update_fps(self, elapsed_ms: float) -> float:
        now = time.perf_counter()
        if self._last_done > 0:
            instant = 1.0 / max(now - self._last_done, 1e-3)
            self._fps = self._fps * 0.8 + instant * 0.2 if self._fps > 0 else instant
        else:
            self._fps = 1000.0 / max(elapsed_ms, 1.0)
        self._last_done = now
        return self._fps

    def _postprocess(
        self, raw: np.ndarray, scale: float, x0: int, y0: int, frame_w: int, frame_h: int
    ) -> list[dict[str, Any]]:
        pred = np.asarray(raw, dtype=np.float32)
        if pred.ndim == 3:
            pred = pred[0].T if pred.shape[1] < pred.shape[2] else pred[0]
        else:
            pred = pred.reshape(-1, pred.shape[-1])
        if pred.shape[1] < 6:
            return []

        # YOLOv8/11: (cx, cy, w, h, 80 class scores); YOLOv5: adds objectness.
        has_objectness = self.has_objectness
        class_scores = pred[:, 5:] if has_objectness else pred[:, 4:]
        cls_ids = np.argmax(class_scores, axis=1)
        confs = class_scores[np.arange(len(pred)), cls_ids]
        if has_objectness:
            confs = confs * pred[:, 4]

        keep = np.where(confs >= CONF_THRESH)[0]
        if keep.size == 0:
            return []
        boxes = pred[keep, :4].copy()
        confs = confs[keep]
        cls_ids = cls_ids[keep]

        # Undo letterbox scaling/padding, then normalize to [0, 1].
        boxes[:, 0] = (boxes[:, 0] - x0) / scale
        boxes[:, 1] = (boxes[:, 1] - y0) / scale
        boxes[:, 2] = boxes[:, 2] / scale
        boxes[:, 3] = boxes[:, 3] / scale
        cx, cy, bw, bh = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
        x1 = np.clip((cx - bw / 2) / frame_w, 0.0, 1.0)
        y1 = np.clip((cy - bh / 2) / frame_h, 0.0, 1.0)
        x2 = np.clip((cx + bw / 2) / frame_w, 0.0, 1.0)
        y2 = np.clip((cy + bh / 2) / frame_h, 0.0, 1.0)
        widths = np.maximum(0.0, x2 - x1)
        heights = np.maximum(0.0, y2 - y1)

        # cv2.dnn.NMSBoxes expects [x, y, w, h].
        nms_boxes = np.stack([x1, y1, widths, heights], axis=1).tolist()
        indices = cv2.dnn.NMSBoxes(nms_boxes, confs.tolist(), CONF_THRESH, IOU_THRESH)
        if len(indices) == 0:
            return []

        results: list[dict[str, Any]] = []
        for i in np.asarray(indices).reshape(-1)[:MAX_DETECTIONS]:
            results.append({
                "label": self._label(int(cls_ids[i])),
                "conf": round(float(confs[i]), 4),
                "cx": round(float((x1[i] + x2[i]) / 2), 5),
                "cy": round(float((y1[i] + y2[i]) / 2), 5),
                "w": round(float(widths[i]), 5),
                "h": round(float(heights[i]), 5),
            })
        return results

    def _infer(self, frame: np.ndarray) -> dict[str, Any]:
        t0 = time.perf_counter()
        frame_w, frame_h = int(frame.shape[1]), int(frame.shape[0])
        if self.session is None:
            return self._skip(frame, "model_unavailable")

        canvas, scale, x0, y0 = letterbox(frame, self.input_size)
        rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
        blob = np.ascontiguousarray(rgb.transpose(2, 0, 1)[None, ...])
        feed = blob if not self.input_float else blob.astype(np.float32) / 255.0
        raw = self.session.run([self.output_name], {self.input_name: feed})[0]
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        detections = self._postprocess(raw, scale, x0, y0, frame_w, frame_h)
        return {
            "skip": False,
            "fps": round(self._update_fps(elapsed_ms), 2),
            "inference_ms": round(elapsed_ms, 2),
            "frame_w": frame_w,
            "frame_h": frame_h,
            "detections": detections,
            "target": select_target(detections),
        }

    def _loop(self) -> None:
        while True:
            with self._cond:
                while self._slot is None and not self._stop:
                    self._cond.wait()
                if self._stop and self._slot is None:
                    return
                job = self._slot
                self._slot = None
            try:
                result = self._infer(job.frame)
            except Exception as exc:  # noqa: BLE001 - keep worker alive
                log.exception("Inference failed")
                result = self._skip(job.frame, f"inference_error: {exc}")
            job.result = result
            job.event.set()

    def submit(self, frame: np.ndarray) -> dict[str, Any]:
        """Replace any waiting frame with this one and wait for its result."""
        with self._cond:
            self._seq += 1
            job = _Job(self._seq, frame, threading.Event())
            if self._slot is not None:
                self._dropped += 1
                self._slot.result = self._skip(self._slot.frame, "superseded")
                self._slot.event.set()
            self._slot = job
            self._cond.notify()

        if not job.event.wait(timeout=INFER_TIMEOUT):
            with self._cond:
                job.result = self._skip(frame, "timeout")
            return job.result
        return job.result or self._skip(frame, "unknown")

    def shutdown(self) -> None:
        with self._cond:
            self._stop = True
            if self._slot is not None:
                self._slot.result = self._skip(self._slot.frame, "shutdown")
                self._slot.event.set()
                self._slot = None
            self._cond.notify_all()


# --------------------------------------------------------------------------- #
# FastAPI application
# --------------------------------------------------------------------------- #
detector: Detector | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global detector
    detector = Detector(ensure_model())
    yield
    detector.shutdown()
    detector = None


app = FastAPI(title="YOLO Detect API", lifespan=lifespan)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/detect", response_model=None)
async def detect(request: Request) -> Any:
    provided_key = request.headers.get("X-API-Key", "")
    if not hmac.compare_digest(provided_key, API_KEY):
        return JSONResponse({"detail": "Missing or invalid X-API-Key"}, status_code=401)

    media_type = request.headers.get("Content-Type", "").split(";")[0].strip().lower()
    if media_type != "image/jpeg":
        return JSONResponse({"detail": "Content-Type must be image/jpeg"}, status_code=415)

    body = await request.body()
    if not body:
        return JSONResponse({"detail": "Empty request body"}, status_code=400)
    if len(body) > MAX_BODY_BYTES:
        return JSONResponse({"detail": "JPEG exceeds 10 MB limit"}, status_code=413)

    frame = cv2.imdecode(np.frombuffer(body, np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        return JSONResponse({"detail": "Could not decode JPEG"}, status_code=400)

    assert detector is not None
    return await run_in_threadpool(detector.submit, frame)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host=HOST, port=PORT)
