"""Этап 5. Оптимизация инференса: FP32 vs FP16 (GPU) vs ONNX vs ONNX INT8 (CPU).

python optimize.py --weights runs/improved/weights/best.pt
Результат: results/optimization.md, results/speed_quality.png, weights/best.{pt,onnx}
"""
import argparse
import shutil
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

from config import IMGSZ, RESULTS, WEIGHTS, YOLO_DIR, load_model


def bench(model, imgs, imgsz, device, half=False, warm=5):
    for im in imgs[:warm]:
        model.predict(im, imgsz=imgsz, device=device, half=half, verbose=False)
    ts = []
    for im in imgs:
        t = time.perf_counter()
        model.predict(im, imgsz=imgsz, device=device, half=half, verbose=False)
        ts.append((time.perf_counter() - t) * 1000)
    return float(np.mean(ts)), float(np.percentile(ts, 95))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--imgsz", type=int, default=IMGSZ)
    ap.add_argument("--n", type=int, default=100, help="снимков для замера скорости")
    a = ap.parse_args()
    RESULTS.mkdir(exist_ok=True)
    WEIGHTS.mkdir(exist_ok=True)

    data = str(YOLO_DIR / "dataset.yaml")
    files = sorted((YOLO_DIR / "images/test").glob("*.*"))[: a.n]
    imgs = [cv2.imread(str(f)) for f in files]
    pt = Path(a.weights)
    rows = []

    def add(name, device, path, half=False, val_device=None):
        m = load_model(path)
        r = m.val(data=data, split="test", imgsz=a.imgsz, half=half,
                  device=val_device if val_device is not None else device,
                  batch=1, verbose=False, plots=False)
        mean, p95 = bench(m, imgs, a.imgsz, device, half)
        rows.append({"variant": name, "device": device,
                     "size_MB": Path(path).stat().st_size / 1e6,
                     "mean_ms": mean, "p95_ms": p95,
                     "mAP50": r.box.map50, "mAP50-95": r.box.map})
        print(rows[-1])

    add("PyTorch FP32", "cpu", pt)
    if torch.cuda.is_available():
        add("PyTorch FP32", 0, pt)
        add("PyTorch FP16", 0, pt, half=True)

    onnx_fp32 = Path(load_model(pt).export(format="onnx", imgsz=a.imgsz, simplify=False, opset=17))
    add("ONNX FP32", "cpu", onnx_fp32)

    try:  # динамическая INT8-квантизация весов
        import onnx
        from onnxruntime.quantization import QuantType, quantize_dynamic
        q_path = onnx_fp32.with_name(onnx_fp32.stem + "_int8.onnx")
        quantize_dynamic(str(onnx_fp32), str(q_path), weight_type=QuantType.QUInt8)
        orig, q = onnx.load(str(onnx_fp32)), onnx.load(str(q_path))
        del q.metadata_props[:]
        q.metadata_props.extend(orig.metadata_props)  # имена классов, imgsz и т.д.
        onnx.save(q, str(q_path))
        add("ONNX INT8 (dynamic)", "cpu", q_path)
    except Exception as e:  # noqa: BLE001
        print("[warn] INT8 не удалось:", e)

    df = pd.DataFrame(rows)
    base = df.iloc[0]
    df["speedup_vs_cpu_fp32"] = base.mean_ms / df.mean_ms
    df["dmAP50-95"] = df["mAP50-95"] - base["mAP50-95"]
    df.to_csv(RESULTS / "optimization.csv", index=False)

    from evaluate import md_table
    (RESULTS / "optimization.md").write_text("## Скорость / качество\n\n" + md_table(df) + "\n")
    print(md_table(df))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.figure(figsize=(6, 4))
    for _, r in df.iterrows():
        plt.scatter(r.mean_ms, r["mAP50-95"], s=60)
        plt.annotate(f"{r.variant}\n({r.device})", (r.mean_ms, r["mAP50-95"]), fontsize=7)
    plt.xscale("log"); plt.xlabel("Задержка, мс (log)"); plt.ylabel("mAP50-95 (test)")
    plt.grid(alpha=.3); plt.tight_layout()
    plt.savefig(RESULTS / "speed_quality.png", dpi=150)

    shutil.copy(pt, WEIGHTS / "best.pt")
    shutil.copy(onnx_fp32, WEIGHTS / "best.onnx")
    print("Веса для сервиса: weights/best.onnx, weights/best.pt")


if __name__ == "__main__":
    main()
