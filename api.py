"""FastAPI-сервис.  uvicorn api:app --host 0.0.0.0 --port 8000  ->  /docs (Swagger UI)"""
import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import Response

from infer import get_model, predict

MAX_BYTES = 10 * 1024 * 1024
app = FastAPI(title="Steel surface defect detection (NEU-DET)", version="1.0")


def _decode(file: UploadFile) -> np.ndarray:
    data = file.file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "Файл больше 10 МБ")
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(400, "Не удалось прочитать изображение")
    return img


@app.on_event("startup")
def _warmup():
    get_model()


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict_json(file: UploadFile = File(...), conf: float = Query(0.25, ge=0.01, le=0.99)):
    dets, _, ms = predict(_decode(file), conf)
    return {"count": len(dets), "latency_ms": round(ms, 1), "detections": dets}


@app.post("/predict/image")
def predict_image(file: UploadFile = File(...), conf: float = Query(0.25, ge=0.01, le=0.99)):
    _, vis, _ = predict(_decode(file), conf)
    ok, png = cv2.imencode(".png", vis)
    return Response(png.tobytes(), media_type="image/png")
