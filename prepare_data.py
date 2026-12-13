"""Этап 2. Загрузка NEU-DET, очистка, стратифицированный сплит без утечек, конвертация в YOLO.

Поддерживаются разметка Pascal VOC (.xml, как в оригинальном NEU-DET) и
YOLO (.txt в папках с 'label' в пути).

Примеры:
  python prepare_data.py                      # скачать с HF (KeenForgeAI/NEU-DET-corrected)
  python prepare_data.py --src path/to/NEU-DET  # локальная копия
"""
import argparse
import hashlib
import re
import shutil
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

import cv2
import pandas as pd
from sklearn.model_selection import train_test_split

from config import CLASSES, DATA, RESULTS, SEED, YOLO_DIR

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}
KEY2ID = {re.sub("[^a-z]", "", c): i for i, c in enumerate(CLASSES)}


def cls_id(name: str) -> int:
    key = re.sub("[^a-z]", "", name.lower())
    if key not in KEY2ID:
        raise ValueError(f"Неизвестный класс: {name!r}")
    return KEY2ID[key]


def parse_voc(xml_path: Path):
    root = ET.parse(xml_path).getroot()
    boxes = []
    for obj in root.iter("object"):
        c = cls_id(obj.find("name").text)
        bb = obj.find("bndbox")
        x1, y1, x2, y2 = (float(bb.find(t).text) for t in ("xmin", "ymin", "xmax", "ymax"))
        boxes.append((c, x1, y1, x2, y2))
    return boxes


def parse_yolo_txt(txt_path: Path, w: int, h: int):
    boxes = []
    for line in txt_path.read_text().splitlines():
        p = line.split()
        if len(p) < 5:
            continue
        c, cx, cy, bw, bh = int(p[0]), *map(float, p[1:5])
        boxes.append((c, (cx - bw / 2) * w, (cy - bh / 2) * h,
                      (cx + bw / 2) * w, (cy + bh / 2) * h))
    return boxes


def collect(src: Path):
    imgs, xmls, txts = {}, {}, {}
    for p in src.rglob("*"):
        if p.suffix.lower() in IMG_EXT:
            if p.stem in imgs:
                print(f"[warn] дубликат имени {p.stem}, пропуск {p}")
                continue
            imgs[p.stem] = p
        elif p.suffix.lower() == ".xml":
            xmls[p.stem] = p
        elif p.suffix.lower() == ".txt" and "label" in str(p.parent).lower():
            txts[p.stem] = p
    return imgs, xmls, txts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, default=None)
    ap.add_argument("--hf-repo", default="KeenForgeAI/NEU-DET-corrected")
    ap.add_argument("--out", type=Path, default=YOLO_DIR)
    a = ap.parse_args()

    src = a.src
    if src is None:
        from huggingface_hub import snapshot_download
        src = Path(snapshot_download(a.hf_repo, repo_type="dataset",
                                     local_dir=DATA / "raw"))
    imgs, xmls, txts = collect(src)
    if not imgs:
        raise SystemExit(f"В {src} не найдено изображений. Проверьте структуру датасета.")
    print(f"Найдено: {len(imgs)} изображений, {len(xmls)} xml, {len(txts)} txt")

    # --- чистка: нечитаемые файлы, пустая разметка, дубликаты по хэшу ---
    records, seen = [], {}
    dropped = Counter()
    for stem, ipath in sorted(imgs.items()):
        im = cv2.imread(str(ipath))
        if im is None:
            dropped["unreadable"] += 1
            continue
        h, w = im.shape[:2]
        if stem in xmls:
            boxes = parse_voc(xmls[stem])
        elif stem in txts:
            boxes = parse_yolo_txt(txts[stem], w, h)
        else:
            dropped["no_annotation"] += 1
            continue
        clean = []
        for c, x1, y1, x2, y2 in boxes:
            x1, x2 = max(0, min(x1, x2)), min(w, max(x1, x2))
            y1, y2 = max(0, min(y1, y2)), min(h, max(y1, y2))
            if x2 - x1 >= 2 and y2 - y1 >= 2:
                clean.append((c, x1, y1, x2, y2))
        if not clean:
            dropped["empty_boxes"] += 1
            continue
        digest = hashlib.md5(ipath.read_bytes()).hexdigest()
        if digest in seen:
            dropped["duplicate_image"] += 1
            continue
        seen[digest] = stem
        dominant = Counter(b[0] for b in clean).most_common(1)[0][0]
        records.append(dict(stem=stem, path=ipath, w=w, h=h, boxes=clean, dom=dominant))
    print("Отброшено:", dict(dropped), "| осталось:", len(records))

    # --- сплит 70/15/15, стратификация по доминирующему классу ---
    df = pd.DataFrame(records)
    tr, rest = train_test_split(df, test_size=0.30, stratify=df.dom, random_state=SEED)
    va, te = train_test_split(rest, test_size=0.50, stratify=rest.dom, random_state=SEED)
    splits = {"train": tr, "val": va, "test": te}
    assert not (set(tr.stem) & set(va.stem) | set(tr.stem) & set(te.stem) | set(va.stem) & set(te.stem))

    if a.out.exists():
        shutil.rmtree(a.out)
    rows = []
    for name, part in splits.items():
        (a.out / "images" / name).mkdir(parents=True)
        (a.out / "labels" / name).mkdir(parents=True)
        for r in part.itertuples():
            shutil.copy(r.path, a.out / "images" / name / f"{r.stem}{r.path.suffix.lower()}")
            lines = []
            for c, x1, y1, x2, y2 in r.boxes:
                lines.append(f"{c} {(x1+x2)/2/r.w:.6f} {(y1+y2)/2/r.h:.6f} "
                             f"{(x2-x1)/r.w:.6f} {(y2-y1)/r.h:.6f}")
                rows.append(dict(split=name, cls=CLASSES[c], w_px=x2 - x1, h_px=y2 - y1,
                                 area_frac=(x2 - x1) * (y2 - y1) / (r.w * r.h)))
            (a.out / "labels" / name / f"{r.stem}.txt").write_text("\n".join(lines))

    names = "\n".join(f"  {i}: {c}" for i, c in enumerate(CLASSES))
    base = f"path: {a.out.resolve()}\n"
    (a.out / "dataset.yaml").write_text(
        base + "train: images/train\nval: images/val\ntest: images/test\nnames:\n" + names + "\n")
    # вариант с CutPaste-изображениями (только train!)
    (a.out / "dataset_cp.yaml").write_text(
        base + "train: [images/train, images/train_cp]\nval: images/val\ntest: images/test\nnames:\n"
        + names + "\n")

    stats = pd.DataFrame(rows)
    RESULTS.mkdir(exist_ok=True)
    stats.to_csv(RESULTS / "data_stats.csv", index=False)
    print("\nОбъекты по сплитам и классам:")
    print(stats.groupby(["split", "cls"]).size().unstack(0).fillna(0).astype(int))
    print("\nМедианный размер бокса, px:")
    print(stats.groupby("cls")[["w_px", "h_px"]].median().round(1))
    print("\nГотово ->", a.out)


if __name__ == "__main__":
    main()
