"""FastAPI 后端：图片上传推理和 RTSP MJPEG 视频流。"""

from __future__ import annotations

import threading
from collections.abc import Generator
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from RTdert_test import TunnelInferenceEngine


app = FastAPI(
    title="Tunnel Inspection API",
    version="1.0.0",
    description="隧道图片和 RTSP 视频流检测服务",
)

FRONT_DIR = Path(__file__).resolve().parent / "front"
if FRONT_DIR.is_dir():
    app.mount("/front", StaticFiles(directory=str(FRONT_DIR), html=True), name="front")

_engine: TunnelInferenceEngine | None = None
_engine_init_lock = threading.Lock()


class RTSPStreamRequest(BaseModel):
    url: str


def get_engine() -> TunnelInferenceEngine:
    """懒加载并复用推理模型，避免每个请求重复加载权重。"""
    global _engine
    if _engine is None:
        with _engine_init_lock:
            if _engine is None:
                _engine = TunnelInferenceEngine()
    return _engine


def encode_jpeg(image: np.ndarray) -> bytes:
    success, buffer = cv2.imencode(
        ".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), 90]
    )
    if not success:
        raise HTTPException(status_code=500, detail="结果图片编码失败")
    return buffer.tobytes()


def decode_upload(data: bytes) -> np.ndarray:
    if not data:
        raise HTTPException(status_code=400, detail="上传文件为空")
    image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise HTTPException(status_code=415, detail="上传文件不是有效图片")
    return image


def mjpeg_frames(
    capture: cv2.VideoCapture,
    engine: TunnelInferenceEngine,
    source: str,
) -> Generator[bytes, None, None]:
    """读取 RTSP/视频流并输出 multipart MJPEG 帧。"""
    frame_index = 0
    try:
        while True:
            success, frame = capture.read()
            if not success:
                break
            frame_index += 1
            annotated = engine.infer(frame, f"{source}: frame {frame_index}")
            encoded = encode_jpeg(annotated)
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n"
                b"Content-Length: "
                + str(len(encoded)).encode("ascii")
                + b"\r\n\r\n"
                + encoded
                + b"\r\n"
            )
    finally:
        capture.release()


def open_stream(url: str) -> cv2.VideoCapture:
    capture = cv2.VideoCapture(url)
    if not capture.isOpened():
        capture.release()
        raise HTTPException(status_code=502, detail=f"无法打开视频流: {url}")
    return capture


@app.get("/healthz")
def healthz() -> dict[str, object]:
    return {
        "status": "ok",
        "models_loaded": _engine is not None,
    }


@app.post("/api/v1/images/infer")
async def infer_image(file: UploadFile = File(...)) -> Response:
    """上传一张图片，返回带检测框和区域标注的 JPG。"""
    image = decode_upload(await file.read())
    engine = await run_in_threadpool(get_engine)
    annotated = await run_in_threadpool(
        engine.infer, image, file.filename or "upload"
    )
    return Response(
        content=encode_jpeg(annotated),
        media_type="image/jpeg",
        headers={"Content-Disposition": 'inline; filename="result.jpg"'},
    )


@app.get("/api/v1/rtsp/stream")
def stream_rtsp(
    url: str = Query(..., min_length=1, description="RTSP 地址或本地视频路径"),
) -> StreamingResponse:
    """读取 RTSP 并以 MJPEG 方式返回实时标注流。"""
    capture = open_stream(url)
    return StreamingResponse(
        mjpeg_frames(capture, get_engine(), url),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


@app.post("/api/v1/rtsp/stream")
def stream_rtsp_post(request: RTSPStreamRequest) -> StreamingResponse:
    """POST 版本的 RTSP MJPEG 接口，适合前端传 JSON。"""
    return stream_rtsp(request.url)


@app.get("/")
def root() -> dict[str, object]:
    return {
        "service": "tunnel-inspection",
        "frontend": "/front/",
        "docs": "/docs",
        "endpoints": [
            "POST /api/v1/images/infer",
            "GET /api/v1/rtsp/stream?url=...",
            "POST /api/v1/rtsp/stream",
        ],
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=False)
