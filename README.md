# Вариант 18. Дефектоскопия стального проката (NEU-DET, YOLOv8 / RT-DETR)

6 классов дефектов: crazing, inclusion, patches, pitted_surface, rolled-in_scale, scratches.
Усложняющий фактор: мелкие дефекты → апскейл до 640 px, CutPaste + MixUp.

## Запуск (Colab T4 или ноутбук)
```bash
make install
make data        # загрузка, чистка, сплит 70/15/15 (стратификация, дедупликация по хэшу)
make baseline    # YOLOv8n, без MixUp/CutPaste
make improved    # YOLOv8s + CutPaste + MixUp
make eval        # results/metrics.md, runs/eval/*/confusion_matrix.png
make optimize    # FP32/FP16/ONNX/INT8 -> results/optimization.md, weights/best.onnx
make errors      # results/errors/ (summary.md, errors.csv, картинки)
make run         # Streamlit-демо    |   make api -> http://localhost:8000/docs
```
Доп. эксперимент: `make rtdetr`, затем добавить его веса в `evaluate.py --weights`.

## Соответствие этапам курсовой
1 — Problem Statement (пишется вручную) · 2 — `prepare_data.py` · 3 — `train.py` ·
4 — `evaluate.py` · 5 — `augment_cutpaste.py`, `optimize.py` · 6 — `api.py`, `app.py`, `Dockerfile` ·
7 — `error_analysis.py` · 8 — презентация.
