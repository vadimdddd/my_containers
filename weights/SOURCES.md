# Откуда брать веса

Сами файлы весов в репозиторий не входят. Они лежат на диске в `weights/` и в git не коммитятся.
В каждой папке есть `SOURCES.txt`: локальный путь и ссылка, откуда файл скачивается.

Снимок Hugging Face кладётся так:

```bash
hf download Qwen/Qwen3-VL-2B-Instruct --local-dir weights/hf/Qwen/Qwen3-VL-2B-Instruct
```

Контейнер сначала ищет этот каталог, и только если его нет, качает модель сам.

| Папка | Что внутри | Ссылки |
| --- | --- | --- |
| `detectron2/` | 3 | [`detectron2/SOURCES.txt`](detectron2/SOURCES.txt) |
| `dfine/` | 1 | [`dfine/SOURCES.txt`](dfine/SOURCES.txt) |
| `efficientsam/` | 1 | [`efficientsam/SOURCES.txt`](efficientsam/SOURCES.txt) |
| `hf/` | 32 | [`hf/SOURCES.txt`](hf/SOURCES.txt) |
| `layoutparser/` | 2 | [`layoutparser/SOURCES.txt`](layoutparser/SOURCES.txt) |
| `mm_grounding_dino/` | 1 | [`mm_grounding_dino/SOURCES.txt`](mm_grounding_dino/SOURCES.txt) |
| `mmaction2/` | 2 | [`mmaction2/SOURCES.txt`](mmaction2/SOURCES.txt) |
| `mmagic/` | 2 | [`mmagic/SOURCES.txt`](mmagic/SOURCES.txt) |
| `mmdet/` | 4 | [`mmdet/SOURCES.txt`](mmdet/SOURCES.txt) |
| `mmdet3d/` | 1 | [`mmdet3d/SOURCES.txt`](mmdet3d/SOURCES.txt) |
| `mmocr/` | 1 | [`mmocr/SOURCES.txt`](mmocr/SOURCES.txt) |
| `mmpose/` | 1 | [`mmpose/SOURCES.txt`](mmpose/SOURCES.txt) |
| `mmpretrain/` | 1 | [`mmpretrain/SOURCES.txt`](mmpretrain/SOURCES.txt) |
| `mmrotate/` | 1 | [`mmrotate/SOURCES.txt`](mmrotate/SOURCES.txt) |
| `mmseg/` | 5 | [`mmseg/SOURCES.txt`](mmseg/SOURCES.txt) |
| `mmtracking/` | 2 | [`mmtracking/SOURCES.txt`](mmtracking/SOURCES.txt) |
| `paddleocr/` | 8 | [`paddleocr/SOURCES.txt`](paddleocr/SOURCES.txt) |
| `rapidocr/` | 42 | [`rapidocr/SOURCES.txt`](rapidocr/SOURCES.txt) |
| `real_esrgan/` | 1 | [`real_esrgan/SOURCES.txt`](real_esrgan/SOURCES.txt) |
| `retinaface/` | 3 | [`retinaface/SOURCES.txt`](retinaface/SOURCES.txt) |
| `rfdetr/` | 11 | [`rfdetr/SOURCES.txt`](rfdetr/SOURCES.txt) |
| `rtmpose/` | 3 | [`rtmpose/SOURCES.txt`](rtmpose/SOURCES.txt) |
| `torchvision/` | 3 | [`torchvision/SOURCES.txt`](torchvision/SOURCES.txt) |
| `uniface/` | 2 | [`uniface/SOURCES.txt`](uniface/SOURCES.txt) |
| `yolov9/` | 4 | [`yolov9/SOURCES.txt`](yolov9/SOURCES.txt) |

RapidOCR: 42 ONNX с ModelScope, каталог `rapidocr/default_models.yaml` из пакета RapidOCR.
https://github.com/RapidAI/RapidOCR

LayoutParser PubLayNet взят с зеркала `nlpconnect/PubLayNet-faster_rcnn_R_50_FPN_3x`: официальные ссылки Dropbox отдавали HTML.
