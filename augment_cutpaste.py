"""CutPaste-аугментация для детекции (только train).

Вырезает реальные дефекты (по боксам разметки) и вставляет их в случайные места
других train-снимков с мягким краем; в разметку добавляется новый бокс.
Встроенный copy_paste Ultralytics требует масок сегментации, поэтому реализован свой.
Результат -> images/train_cp, labels/train_cp (см. dataset_cp.yaml).
"""
import argparse
import random
import shutil

import cv2
import numpy as np

from config import SEED, YOLO_DIR


def read_labels(p):
    if not p.exists() or not p.read_text().strip():
        return []
    return [list(map(float, l.split())) for l in p.read_text().splitlines() if l.strip()]


def overlaps(box, others):
    x1, y1, x2, y2 = box
    for a, b, c, d in others:
        if min(x2, c) > max(x1, a) and min(y2, d) > max(y1, b):
            return True
    return False


def paste(img, patch, x, y):
    ph, pw = patch.shape[:2]
    mask = np.zeros((ph, pw), np.float32)
    m = max(1, min(ph, pw) // 8)
    mask[m:-m, m:-m] = 1.0
    mask = cv2.GaussianBlur(mask, (0, 0), max(1.0, m / 2))[..., None]
    roi = img[y:y + ph, x:x + pw].astype(np.float32)
    p = patch.astype(np.float32)
    p += (roi.mean() - p.mean()) * 0.5  # частично выравниваем яркость
    img[y:y + ph, x:x + pw] = np.clip(roi * (1 - mask) + p * mask, 0, 255).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--copies", type=int, default=1, help="копий на каждый train-снимок")
    ap.add_argument("--max-paste", type=int, default=3)
    a = ap.parse_args()
    random.seed(SEED)
    np.random.seed(SEED)

    img_dir, lbl_dir = YOLO_DIR / "images/train", YOLO_DIR / "labels/train"
    out_i, out_l = YOLO_DIR / "images/train_cp", YOLO_DIR / "labels/train_cp"
    for d in (out_i, out_l):
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True)

    files = sorted(img_dir.glob("*.*"))
    # банк патчей: (класс, изображение патча)
    bank = []
    for f in files:
        im = cv2.imread(str(f))
        h, w = im.shape[:2]
        for c, cx, cy, bw, bh in read_labels(lbl_dir / f"{f.stem}.txt"):
            x1, y1 = int((cx - bw / 2) * w), int((cy - bh / 2) * h)
            x2, y2 = int((cx + bw / 2) * w), int((cy + bh / 2) * h)
            if x2 - x1 >= 8 and y2 - y1 >= 8:
                bank.append((int(c), im[max(0, y1):y2, max(0, x1):x2].copy()))
    print(f"Патчей в банке: {len(bank)}")

    n = 0
    for f in files:
        for k in range(a.copies):
            im = cv2.imread(str(f))
            h, w = im.shape[:2]
            labels = read_labels(lbl_dir / f"{f.stem}.txt")
            boxes = [((cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h)
                     for _, cx, cy, bw, bh in labels]
            added = 0
            for _ in range(random.randint(1, a.max_paste)):
                c, patch = random.choice(bank)
                s = random.uniform(0.7, 1.3)
                patch = cv2.resize(patch, None, fx=s, fy=s)
                if random.random() < 0.5:
                    patch = patch[:, ::-1]
                if random.random() < 0.5:
                    patch = patch[::-1]
                patch = np.ascontiguousarray(patch)
                ph, pw = patch.shape[:2]
                if ph >= h - 2 or pw >= w - 2:
                    continue
                for _try in range(15):
                    x, y = random.randint(0, w - pw), random.randint(0, h - ph)
                    if not overlaps((x, y, x + pw, y + ph), boxes):
                        paste(im, patch, x, y)
                        boxes.append((x, y, x + pw, y + ph))
                        labels.append([c, (x + pw / 2) / w, (y + ph / 2) / h, pw / w, ph / h])
                        added += 1
                        break
            if not added:
                continue
            name = f"{f.stem}_cp{k}"
            cv2.imwrite(str(out_i / f"{name}.jpg"), im)
            (out_l / f"{name}.txt").write_text(
                "\n".join(f"{int(l[0])} {l[1]:.6f} {l[2]:.6f} {l[3]:.6f} {l[4]:.6f}" for l in labels))
            n += 1
    print(f"Сгенерировано {n} CutPaste-изображений -> {out_i}")


if __name__ == "__main__":
    main()
