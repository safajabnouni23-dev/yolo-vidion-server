# YOLO Detect API (Render.com backend)

Pure Python FastAPI + ONNX Runtime backend for real-time object detection. No frontend code is included.

## Deploy to Render.com (exact steps)

1. Create a new folder containing **only** `main.py`, `requirements.txt`, `Dockerfile`, and this `README.md`, and push it to a GitHub/GitLab repository.
2. In the Render Dashboard, click **New +** → **Web Service**.
3. Connect the repository and click **Connect**.
4. Configure the service:
   - **Name:** `yolo-detect-api` (or any name)
   - **Runtime:** `Docker` (Render auto-detects the `Dockerfile`; select **Dockerfile** if asked)
   - **Branch:** `main`
   - **Instance Type:** `Starter` (512 MB RAM / 0.5 CPU) works for 320x320 YOLOv8n; use `Standard` (2 GB RAM / 1 CPU) for lower latency under concurrent load
   - **Health Check Path:** `/health`
5. Under **Environment Variables**, add:
   - `API_KEY` = a long random secret (e.g. `openssl rand -hex 24`). `PORT` is injected automatically by Render (defaults to `8000` locally); `main.py` and the Dockerfile both read `$PORT`.
   - Optional: `CONF_THRESH` (default `0.25`), `IOU_THRESH` (default `0.45`), `ORT_THREADS` (default `2`), `MODEL_DIR` (default `/app`, set to a mounted disk path if you want the model cached across deploys).
6. Click **Create Web Service**. On first boot the container installs pip packages and automatically downloads `yolov8n.onnx` (~12.7 MB, 320x320) into `/app`; subsequent boots reuse a local `yolo11n.onnx` or `yolov8n.onnx` if present, otherwise re-download on Render's ephemeral filesystem. Wait until the logs show `Application startup complete` and `GET /health` returns `{"status":"ok"}`.
7. Copy the service URL (`https://<name>.onrender.com`) and call `/detect` with the `X-API-Key` header.

### Local run (optional)

```bash
pip install -r requirements.txt
API_KEY=secret python main.py
# or: docker build -t yolo-detect-api . && docker run -p 8000:8000 -e API_KEY=secret yolo-detect-api
```

## API

### `GET /health`

Returns `{"status":"ok"}`. No API key required.

### `POST /detect`

- **Headers:** `Content-Type: image/jpeg`, `X-API-Key: <API_KEY>`
- **Body:** raw JPEG bytes (not multipart, not base64), max 10 MB
- **Auth errors:** `401` missing/wrong key, `415` wrong Content-Type, `400` undecodable JPEG, `413` body too large

Response (all coordinates normalized to `[0, 1]` relative to `frame_w`/`frame_h`):

```json
{
  "skip": false,
  "fps": 31.4,
  "inference_ms": 31.8,
  "frame_w": 640,
  "frame_h": 480,
  "detections": [
    {"label": "person", "conf": 0.88, "cx": 0.5, "cy": 0.52, "w": 0.21, "h": 0.62}
  ],
  "target": {"cx": 0.5, "cy": 0.4, "w": 0.08, "h": 0.1, "label": "head", "conf": 0.88}
}
```

- `detections`: COCO class boxes after confidence filtering and NMS.
- `target`: highest-confidence `head`/`face` box if the model emits one; otherwise an estimated head box derived from the top 20% of the best `person` box; `null` when neither is present.
- `skip`: `true` when a frame was superseded by a newer frame before inference started (or if the model is unavailable / inference timed out). Stale frames are dropped rather than queued.

### Example request

```bash
curl -X POST "https://<name>.onrender.com/detect" \
  -H "Content-Type: image/jpeg" \
  -H "X-API-Key: $API_KEY" \
  --data-binary @frame.jpg
```

## Notes

- Inference runs on CPU via `onnxruntime` with `intra_op_num_threads=2`, `inter_op_num_threads=1`, and a single YOLO input of `320x320` (or the static size of a user-supplied ONNX model).
- A single worker thread with a one-slot mailbox implements latest-frame-wins: incoming frames overwrite any not-yet-started frame, and superseded callers immediately receive `{"skip": true, "reason": "superseded", ...}`.
- To use your own model, place `yolo11n.onnx` or `yolov8n.onnx` in the app directory (or mount it at `MODEL_DIR`) before startup; YOLOv8/11 `(1, 84, N)` and YOLOv5 `(1, 85, N)` output layouts are both supported.
