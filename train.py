"""Этапы 3 и 5. Обучение (дообучение предобученной модели).

Baseline:  python train.py --model yolov8n.pt --name baseline
Улучшенная: python train.py --model yolov8s.pt --name improved --mixup 0.15 --cutpaste
RT-DETR:   python train.py --model rtdetr-l.pt --name rtdetr --mixup 0.15 --batch 8
"""
import argparse
import time

from config import IMGSZ, RUNS, SEED, YOLO_DIR


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="yolov8n.pt")
    ap.add_argument("--name", required=True)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--imgsz", type=int, default=IMGSZ)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--mixup", type=float, default=0.0)
    ap.add_argument("--cutpaste", action="store_true",
                    help="добавить изображения из images/train_cp (запустите augment_cutpaste.py)")
    a = ap.parse_args()

    from ultralytics import RTDETR, YOLO
    model = RTDETR(a.model) if "rtdetr" in a.model.lower() else YOLO(a.model)
    data = YOLO_DIR / ("dataset_cp.yaml" if a.cutpaste else "dataset.yaml")

    t0 = time.time()
    model.train(
        data=str(data), epochs=a.epochs, imgsz=a.imgsz, batch=a.batch,
        mixup=a.mixup,          # MixUp (работает внутри mosaic-конвейера)
        mosaic=1.0, flipud=0.5, fliplr=0.5, degrees=10,  # текстуры стали: симметрии допустимы
        patience=20, seed=SEED, deterministic=True, workers=2, plots=True,
        project=str(RUNS), name=a.name, exist_ok=True,
    )
    print(f"Время обучения: {(time.time() - t0) / 60:.1f} мин")
    print("Лучшие веса:", RUNS / a.name / "weights" / "best.pt")


if __name__ == "__main__":
    main()
