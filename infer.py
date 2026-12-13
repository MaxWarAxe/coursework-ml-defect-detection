"""Общий слой инференса для FastAPI и Streamlit."""
import os
import time
from functools import lru_cache

import numpy as np

from config import CLASSES, IMGSZ, WEIGHTS


@lru_cache(maxsize=1)
def get_model():
    from config import load_model
    default = WEIGHTS / "best.onnx" if (WEIGHTS / "best.onnx").exists() else WEIGHTS / "best.pt"
    path = os.getenv("MODEL_PATH", str(default))
    if not os.path.exists(path):
        raise FileNotFoundError(f"Нет весов: {path}. Запустите `make optimize` или задайте MODEL_PATH.")
    return load_model(path)


def predict(img_bgr: np.ndarray, conf: float = 0.25):
    """Возвращает (список детекций, аннотированное изображение BGR, время мс)."""
    t = time.perf_counter()
    r = get_model().predict(img_bgr, conf=conf, imgsz=IMGSZ, device="cpu", verbose=False)[0]
    ms = (time.perf_counter() - t) * 1000
    dets = [{"class": CLASSES[int(c)], "confidence": round(float(s), 4),
             "bbox_xyxy": [round(float(v), 1) for v in b]}
            for c, s, b in zip(r.boxes.cls, r.boxes.conf, r.boxes.xyxy.cpu().numpy())]
    return dets, r.plot(), ms
