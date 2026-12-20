# CV Tracking, Pose & Keypoint Pipeline

Шесть Docker-контейнеров для трекинга, оценки позы и keypoint detection.

---

## Обзор

| # | Модель | Задача | Лицензия | Особенность |
|---|---|---|---|---|
| 1 | **ByteTrack** | MOT (трекинг) | MIT | Сам находит видео и YOLOv9 ONNX, либо читает JSON/CSV/YOLO txt |
| 2 | **MMTracking** | MOT/SOT/VID | Apache 2.0 | Модульный конструктор |
| 3 | **MMPose** | Pose estimation | Apache 2.0 | 2D body/face/hand/animal |
| 4 | **RTMPose** | Pose (real-time) | Apache 2.0 | SOTA real-time, ONNX/TensorRT |
| 5 | **MMPose Keypoint** | Custom keypoints | Apache 2.0 | Любые точки на объектах |
| 6 | **Detectron2 Keypoint** | Keypoint R-CNN | Apache 2.0 | One category keypoints |

---

## ByteTrack

**Лицензия:** MIT.

**Что это:** не обучаемая модель, а алгоритм трекинга. Контейнер берёт `/workspace/videos/input.mp4` или первый ролик в папке. Рамки он ищет сам: `DETECTIONS` как JSON, CSV или папка YOLO txt, иначе `ONNX_PATH`, иначе свежий `.onnx` в `weights/yolov9` или `runs`. Стартовые веса YOLOv9 экспортируются соседним контейнером с `MODE=export`. Ultralytics не ставится: у того стека AGPL. Код ByteTrack закреплён на коммите `d1bf0191adff59bc8fcfeaa0b33d3d1642552a99`.

**Docker:**
```bash
docker build -f bytetrack_docker -t bytetrack .
docker run --rm --gpus all --shm-size=8g \
  -v /path/to/videos:/workspace/videos \
  -v /path/to/weights:/workspace/weights \
  -v /path/to/runs:/workspace/runs \
  bytetrack
```
Когда выбирать: подсчёт объектов, анализ трафика, поведенческая аналитика.

## MMTracking
Лицензия: Apache 2.0.

Что это: модульный трекер от OpenMMLab. MOT (SORT, DeepSORT, ByteTrack, QDTrack), SOT (SiameseRPN, STARK), VID .

Docker:

```bash
docker build -f mmtracking_docker -t mmtracking .
docker run --rm --gpus all --shm-size=8g \
  -v /path/to/datasets:/workspace/datasets \
  -v /path/to/weights:/workspace/weights \
  -v /path/to/work_dirs:/workspace/work_dirs \
  mmtracking
```
По умолчанию берётся `configs/mot/deepsort/deepsort_faster-rcnn_fpn_4e_mot17-private-half.py`. После обучения тест читает `work_dirs/mmtrack/latest.pth`. Если в датасете одна папка с кадрами, она идёт и в train, и в val.
Когда выбирать: если ты уже в OpenMMLab, нужна модульность.

## MMPose
Лицензия: Apache 2.0.

Что это: модульный pose estimation. 2D body (COCO 17 keypoints), face, hand, animal .

Ключевые цифры:

Swin-T: 72.4 AP (COCO) 

HRNet-W48: 75.1 AP (COCO) 

Docker:

```bash
docker build -f mmpose_docker -t mmpose .
docker run ... -e NUM_KEYPOINTS=17 -e CONFIG=configs/body/2d_kpt_sview_rgb_img/topdown_heatmap/coco/hrnet_w32_coco_256x192.py mmpose
```

Контейнер закреплён на MMPose v0.29.0. Стартовый конфиг: `configs/body/2d_kpt_sview_rgb_img/topdown_heatmap/coco/hrnet_w32_coco_256x192.py`. Если смонтирован `weights/mmpose`, обучение берёт локальный HRNet. `LOAD_FROM=none` отключает это.
Когда выбирать: если нужна модульность и поддержка разных keypoint конфигураций.

## RTMPose
Лицензия: Apache 2.0.

Что это: real-time multi-person pose estimation. CSPNeXt backbone + SimCC head .

Ключевые цифры (Body8):

RTMPose-t: 65.9 AP 

RTMPose-m: 74.9 AP 

RTMPose-l: 76.7 AP 

Docker:

```bash
docker build -f rtmpose_docker -t rtmpose .
docker run --rm --gpus all --shm-size=8g \
  -v /path/to/videos:/workspace/videos \
  -v /path/to/runs:/workspace/runs \
  -v /path/to/weights:/workspace/weights \
  rtmpose

# Обучение
docker run --rm --gpus all --shm-size=8g \
  -v /path/to/datasets:/workspace/datasets \
  -v /path/to/work_dirs:/workspace/work_dirs \
  -v /path/to/logs:/workspace/logs \
  -v /path/to/weights:/workspace/weights \
  -e MODE=train \
  rtmpose
```

По умолчанию контейнер запускает инференс через rtmlib и уже скачанные ONNX. `MODE=train` конвертирует LabelMe, если есть `obj.names`, и учит MMPose. Код закреплён на коммите `5408bc76f5b848cf925a0d1857899011d8c5b497` (тег v1.3.2), конфиг `configs/body_2d_keypoint/rtmpose/coco/rtmpose-s_8xb256-420e_coco-256x192.py`. Если смонтирован `weights/rtmpose`, обучение берёт локальный `rtmpose-s_simcc-coco_pt-aic-coco_420e-256x192-8edcf0d7_20230127.pth`. `LOAD_FROM=none` отключает это.
Когда выбирать: real-time pose, edge deployment.

## MMPose Keypoint (custom)
Лицензия: Apache 2.0.

Что это: MMPose с кастомным датасетом. Для любых точек на объектах (не только human pose) .

Ключевое отличие: keypoint_head.out_channels = NUM_KEYPOINTS, dataset_info.keypoint_num = NUM_KEYPOINTS.

Docker:

```bash
docker build -f mmpose_keypoint_docker -t mmpose-keypoint .
docker run ... -e NUM_KEYPOINTS=4 -e KEYPOINT_NAMES="corner_tl corner_tr corner_bl corner_br" mmpose-keypoint
```
Когда выбирать: промышленная метрология, робототехника (захват), аугментация.

## Detectron2 Keypoint R-CNN
Лицензия: Apache 2.0.

Что это: Faster R-CNN + KeypointHead. Для keypoint detection .

⚠️ Ограничение: Detectron2 поддерживает только одну категорию для keypoints. Все keypoints принадлежат одному классу объектов .

Docker:

```bash
docker build -f detectron2_keypoint_docker -t detectron2-kpts .
docker run ... -e NUM_KEYPOINTS=4 detectron2-kpts
```
Когда выбирать: если нужен один класс объектов с keypoints.

## Какую модель выбирать
| Задача | Рекомендация |
| --- | --- |
| Трекинг: production | ByteTrack |
| Трекинг: OpenMMLab | MMTracking |
| Pose: модульность | MMPose |
| Pose: real-time | RTMPose |
| Custom keypoints (multi-class) | MMPose Keypoint |
| Custom keypoints (one-class) | Detectron2 Keypoint |

### Если подходят несколько
| Задача | Контейнеры | Чем отличаются |
| --- | --- | --- |
| Вести объект по видео | ByteTrack и MMTracking | ByteTrack ведёт рамки из YOLOv9 ONNX или из файла детекций. MMTracking нужен, когда трекер, детектор и конфиг должны быть из OpenMMLab, включая SOT и VID. |
| Поза человека | RTMPose и MMPose | RTMPose рассчитан на real-time и экспорт в ONNX. MMPose шире: тело, лицо, кисть, животные и смена конфига без отдельного контейнера. |
| Свои точки на детали | MMPose Keypoint и Detectron2 Keypoint | MMPose Keypoint держит несколько классов и произвольное число точек. Detectron2 Keypoint проще, когда класс один. |

## Лицензии
Все шесть — MIT или Apache 2.0. Коммерческое использование разрешено.
