"""Этап 7. Анализ ошибок на test: классификация ошибок, зависимость от размера, визуализации.

python error_analysis.py --weights runs/improved/weights/best.pt
Типы: missed (FN), class_confusion, localization (IoU 0.1-0.5), duplicate, false_alarm (фон).
"""
import argparse
from collections import Counter

import cv2
import numpy as np
import pandas as pd

from config import CLASSES, IMGSZ, RESULTS, YOLO_DIR, load_model


def iou(a, b):
    iw = min(a[2], b[2]) - max(a[0], b[0])
    ih = min(a[3], b[3]) - max(a[1], b[1])
    if iw <= 0 or ih <= 0:
        return 0.0
    inter = iw * ih
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--imgsz", type=int, default=IMGSZ)
    ap.add_argument("--top", type=int, default=12, help="сколько снимков с ошибками сохранить")
    a = ap.parse_args()

    out = RESULTS / "errors"
    out.mkdir(parents=True, exist_ok=True)
    model = load_model(a.weights)
    rows, per_img = [], {}
    n_gt = 0

    for f in sorted((YOLO_DIR / "images/test").glob("*.*")):
        im = cv2.imread(str(f))
        h, w = im.shape[:2]
        gts = []
        lp = YOLO_DIR / "labels/test" / f"{f.stem}.txt"
        for l in lp.read_text().splitlines():
            c, cx, cy, bw, bh = int(l.split()[0]), *map(float, l.split()[1:5])
            gts.append((c, [(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h]))
        n_gt += len(gts)
        r = model.predict(im, conf=a.conf, iou=0.5, imgsz=a.imgsz, verbose=False)[0]
        preds = sorted(zip(r.boxes.cls.cpu().numpy().astype(int), r.boxes.conf.cpu().numpy(),
                           r.boxes.xyxy.cpu().numpy()), key=lambda t: -t[1])
        matched, errs = set(), []
        for pc, conf, pb in preds:
            ious = [(iou(pb, g[1]) if j not in matched else -1.0) for j, g in enumerate(gts)]
            j = int(np.argmax(ious)) if ious else -1
            if j >= 0 and ious[j] >= 0.5:
                matched.add(j)
                if gts[j][0] != pc:
                    errs.append(("class_confusion", gts[j][0], pc, conf, ious[j], gts[j][1], pb))
                continue
            all_iou = [iou(pb, g[1]) for g in gts]
            best = int(np.argmax(all_iou)) if all_iou else -1
            if best >= 0 and all_iou[best] >= 0.5:
                errs.append(("duplicate", gts[best][0], pc, conf, all_iou[best], gts[best][1], pb))
            elif best >= 0 and all_iou[best] >= 0.1:
                errs.append(("localization", gts[best][0], pc, conf, all_iou[best], gts[best][1], pb))
            else:
                errs.append(("false_alarm", -1, pc, conf, 0.0, None, pb))
        for j, (c, b) in enumerate(gts):
            if j not in matched:
                errs.append(("missed", c, -1, 0.0, 0.0, b, None))
        for t, gc, pc, conf, io, gb, pb in errs:
            ref = gb if gb is not None else pb
            rows.append(dict(image=f.name, type=t,
                             gt=CLASSES[gc] if gc >= 0 else "-", pred=CLASSES[pc] if pc >= 0 else "-",
                             conf=round(float(conf), 3), iou=round(float(io), 3),
                             w_px=ref[2] - ref[0], h_px=ref[3] - ref[1]))
        per_img[f] = (im, gts, preds, errs)

    df = pd.DataFrame(rows)
    df.to_csv(out / "errors.csv", index=False)
    lines = [f"# Анализ ошибок (test, conf={a.conf})", f"Всего GT-боксов: {n_gt}", "",
             "## Типы ошибок", df.type.value_counts().to_string(), ""]
    if len(df):
        conf_pairs = df[df.type == "class_confusion"].groupby(["gt", "pred"]).size().sort_values(ascending=False)
        lines += ["## Топ путаниц классов (gt -> pred)", conf_pairs.head(8).to_string(), ""]
        missed = df[df.type == "missed"].copy()
        if len(missed):
            missed["size"] = pd.qcut(missed.w_px * missed.h_px, 3, labels=["малые", "средние", "крупные"],
                                     duplicates="drop")
            lines += ["## Пропуски по размеру бокса", missed["size"].value_counts().to_string(), "",
                      "## Пропуски по классам", missed["gt"].value_counts().to_string(), ""]
    (out / "summary.md").write_text("\n".join(lines))
    print("\n".join(lines))

    # визуализации: снимки с наибольшим числом ошибок
    ranked = sorted(per_img.items(), key=lambda kv: -len(kv[1][3]))[: a.top]
    for f, (im, gts, preds, errs) in ranked:
        if not errs:
            continue
        s = 3
        vis = cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
        for c, b in gts:
            p1, p2 = (int(b[0] * s), int(b[1] * s)), (int(b[2] * s), int(b[3] * s))
            cv2.rectangle(vis, p1, p2, (0, 200, 0), 2)
            cv2.putText(vis, f"GT:{CLASSES[c]}", (p1[0], max(12, p1[1] - 4)), 0, 0.5, (0, 200, 0), 1)
        for pc, conf, b in preds:
            p1, p2 = (int(b[0] * s), int(b[1] * s)), (int(b[2] * s), int(b[3] * s))
            cv2.rectangle(vis, p1, p2, (0, 0, 255), 2)
            cv2.putText(vis, f"P:{CLASSES[pc]} {conf:.2f}", (p1[0], p2[1] + 14), 0, 0.5, (0, 0, 255), 1)
        cv2.putText(vis, ",".join(sorted({e[0] for e in errs})), (5, 18), 0, 0.6, (255, 0, 0), 2)
        cv2.imwrite(str(out / f"err_{f.stem}.png"), vis)
    print(f"Визуализации: {out} (зелёный = GT, красный = предсказание)")


if __name__ == "__main__":
    main()
