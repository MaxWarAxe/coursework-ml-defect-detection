## Метрики на test

| model | mAP50 | mAP50-95 | precision | recall | infer_ms |
|---|---|---|---|---|---|
| baseline | 0.763 | 0.415 | 0.688 | 0.718 | 3.948 |
| improved | 0.745 | 0.410 | 0.718 | 0.706 | 8.285 |

## AP50 по классам

| model | crazing | inclusion | patches | pitted_surface | rolled-in_scale | scratches |
|---|---|---|---|---|---|---|
| baseline | 0.399 | 0.857 | 0.930 | 0.895 | 0.615 | 0.883 |
| improved | 0.329 | 0.804 | 0.926 | 0.906 | 0.597 | 0.906 |
