.PHONY: install data augment baseline improved rtdetr eval optimize errors run api docker

install:    ; pip install -r requirements.txt
data:       ; python prepare_data.py
augment:    ; python augment_cutpaste.py --copies 1
baseline:   ; python train.py --model yolov8n.pt --name baseline
improved:   augment ; python train.py --model yolov8s.pt --name improved --mixup 0.15 --cutpaste
rtdetr:     ; python train.py --model rtdetr-l.pt --name rtdetr --mixup 0.15 --batch 8
eval:       ; python evaluate.py --weights baseline=runs/baseline/weights/best.pt improved=runs/improved/weights/best.pt
optimize:   ; python optimize.py --weights runs/improved/weights/best.pt
errors:     ; python error_analysis.py --weights runs/improved/weights/best.pt
run:        ; python -m streamlit run app.py
api:        ; python -m uvicorn api:app --host 0.0.0.0 --port 8900
docker:     ; docker build -t neu-det . && docker run -p 8000:8000 neu-det
