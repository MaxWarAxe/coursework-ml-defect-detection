"""Общие пути и константы проекта (вариант 18: дефектоскопия, NEU-DET)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
YOLO_DIR = DATA / "yolo"
RUNS = ROOT / "runs"
RESULTS = ROOT / "results"
WEIGHTS = ROOT / "weights"

CLASSES = ["crazing", "inclusion", "patches", "pitted_surface",
           "rolled-in_scale", "scratches"]
SEED = 42
IMGSZ = 640  # снимки 200x200 апскейлим: мелкие дефекты лучше видны на 640


def load_model(path):
    """Загружает YOLO или RT-DETR по весам (.pt / .onnx)."""
    from ultralytics import YOLO, RTDETR
    path = str(path)
    m = YOLO(path, task="detect")
    if type(m.model).__name__ == "RTDETRDetectionModel":
        m = RTDETR(path)
    return m
