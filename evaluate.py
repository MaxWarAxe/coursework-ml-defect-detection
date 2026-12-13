"""Этап 4. Оценка на test: mAP, P/R, AP по классам, матрица ошибок, сравнение с baseline.

python evaluate.py --weights baseline=runs/baseline/weights/best.pt improved=runs/improved/weights/best.pt
"""
import argparse
import json

import pandas as pd

from config import CLASSES, IMGSZ, RESULTS, RUNS, YOLO_DIR, load_model


def md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(f"{v:.3f}" if isinstance(v, float) else str(v) for v in r) + " |")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", nargs="+", required=True, help="имя=путь")
    ap.add_argument("--imgsz", type=int, default=IMGSZ)
    ap.add_argument("--data", default=str(YOLO_DIR / "dataset.yaml"))
    a = ap.parse_args()
    RESULTS.mkdir(exist_ok=True)

    summary, per_class = [], {}
    for item in a.weights:
        name, path = item.split("=", 1)
        r = load_model(path).val(data=a.data, split="test", imgsz=a.imgsz, conf=0.001,
                                 iou=0.6, plots=True, project=str(RUNS / "eval"),
                                 name=name, exist_ok=True)
        b = r.box
        summary.append({"model": name, "mAP50": b.map50, "mAP50-95": b.map,
                        "precision": b.mp, "recall": b.mr,
                        "infer_ms": r.speed["inference"]})
        per_class[name] = {CLASSES[int(c)]: float(b.ap50[i]) for i, c in enumerate(b.ap_class_index)}
        print(f"{name}: mAP50={b.map50:.3f} mAP50-95={b.map:.3f}")

    s = pd.DataFrame(summary)
    pc = pd.DataFrame(per_class).T.reset_index().rename(columns={"index": "model"})
    text = ("## Метрики на test\n\n" + md_table(s) + "\n\n## AP50 по классам\n\n" + md_table(pc) + "\n")
    (RESULTS / "metrics.md").write_text(text)
    (RESULTS / "metrics.json").write_text(json.dumps({"summary": summary, "per_class": per_class},
                                                     indent=2, ensure_ascii=False))
    print("\n" + text)
    print("Матрицы ошибок и PR-кривые: runs/eval/<имя>/")


if __name__ == "__main__":
    main()
