# CV Tracking, Pose & Keypoint Pipeline

Десять Docker-контейнеров для трекинга, оценки позы и keypoint detection.

---

## Обзор

| # | Модель | Задача | Лицензия | Особенность |
|---|---|---|---|---|
| 1 | **ByteTrack** | MOT (трекинг) | MIT | Сам находит видео и YOLOv9 ONNX, либо читает JSON/CSV/YOLO txt |
| 2 | **SORT** | MOT (трекинг) | свой код контейнера | Простой baseline: Калман и IoU |
| 3 | **DeepSORT** | MOT (трекинг) | MIT | ByteTrack-подобный вход плюс внешний вид объекта |
| 4 | **OC-SORT** | MOT (трекинг) | MIT | Устойчивее к перекрытиям и нелинейному движению |
| 5 | **BoT-SORT** | MOT (трекинг) | MIT | Компенсация движения камеры, без ReID-весов |
| 6 | **MMTracking** | MOT/SOT/VID | Apache 2.0 | Модульный конструктор |
| 7 | **MMPose** | Pose estimation | Apache 2.0 | 2D body/face/hand/animal |
| 8 | **RTMPose** | Pose (real-time) | Apache 2.0 | SOTA real-time, ONNX/TensorRT |
| 9 | **MMPose Keypoint** | Custom keypoints | Apache 2.0 | Любые точки на объектах |
| 10 | **Detectron2 Keypoint** | Keypoint R-CNN | Apache 2.0 | One category keypoints |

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


## SORT

**Лицензия:** исходный репозиторий `abewley/sort` распространяется под GPL-3.0 и в коллекцию не входит. Контейнер содержит свою реализацию опубликованного алгоритма SORT: фильтр Калмана и сопоставление рамок по IoU.

**Что это:** самый простой трекер для сравнения. Он не смотрит на внешний вид объекта и плохо переживает долгие перекрытия. Зато по нему видно, что даёт более сложный трекер на том же видео и том же детекторе. Вход тот же, что у ByteTrack: видео в `/workspace/videos`, рамки из `DETECTIONS` или YOLOv9 ONNX. Выход: `runs/tracked.mp4`, `runs/tracks.csv` и `logs/track.log`.

**Docker:**
```bash
docker build -f sort_docker -t sort .
docker run --rm --gpus all --shm-size=8g \
  -v /path/to/videos:/workspace/videos \
  -v /path/to/weights:/workspace/weights \
  -v /path/to/runs:/workspace/runs \
  sort
```
Когда выбирать: нужен простой baseline перед сравнением ByteTrack, OC-SORT, DeepSORT и BoT-SORT.

## DeepSORT

**Лицензия:** MIT. Контейнер ставит `deep-sort-realtime==1.3.2`. Исходный `nwojke/deep_sort` под GPL-3.0 не используется. Внешний вид объекта считает MobileNetV2 из torchvision.

**Что это:** трекер склеивает рамки не только по положению, но и по внешнему виду. Это полезно, когда два похожих объекта проходят рядом и одной геометрии мало. Вход и выход те же, что у ByteTrack. Внешний вид считает MobileNetV2: файл `weights/torchvision/mobilenet_v2-7ebf99e0.pth`, иначе torchvision скачает его сам.

**Docker:**
```bash
docker build -f deepsort_docker -t deepsort .
docker run --rm --gpus all --shm-size=8g \
  -v /path/to/videos:/workspace/videos \
  -v /path/to/weights:/workspace/weights \
  -v /path/to/runs:/workspace/runs \
  deepsort
```
Когда выбирать: объекты часто перекрываются, и важно не путать их номера.

## OC-SORT

**Лицензия:** MIT. Код `noahcao/OC_SORT` закреплён на коммите `8462e7e729a93ccd3bd995c0a79a890336cb3a0b`.

**Что это:** развитие SORT. Трекер лучше держит объект, если движение неровное или детектор на несколько кадров потерял рамку. Вход и выход те же, что у ByteTrack.

**Docker:**
```bash
docker build -f ocsort_docker -t ocsort .
docker run --rm --gpus all --shm-size=8g \
  -v /path/to/videos:/workspace/videos \
  -v /path/to/weights:/workspace/weights \
  -v /path/to/runs:/workspace/runs \
  ocsort
```
Когда выбирать: толпа, резкие повороты, краткие пропадания детекции.

## BoT-SORT

**Лицензия:** MIT. Код `NirAharon/BoT-SORT` закреплён на коммите `251985436d6712aaf682aaaf5f71edb4987224bd`. Веса ReID контейнер не качает: у файла `mot17_sbs_S50.pth` нет отдельного подтверждённого MIT или Apache 2.0. По умолчанию работает движение и компенсация камеры `CMC=sparseOptFlow`.

**Что это:** трекер учитывает, что камера сама может двигаться, и поправляет предсказание рамок. Для сравнения с ByteTrack этого достаточно. Вход и выход те же, что у ByteTrack. ReID выключен, поэтому контейнер не импортирует FastReID и не качает `mot17_sbs_S50.pth`.

**Docker:**
```bash
docker build -f botsort_docker -t botsort .
docker run --rm --gpus all --shm-size=8g \
  -v /path/to/videos:/workspace/videos \
  -v /path/to/weights:/workspace/weights \
  -v /path/to/runs:/workspace/runs \
  botsort
```
Когда выбирать: камера движется, сцена сложнее, чем у неподвижного ByteTrack.

## Как сравнить трекеры

Все пять простых трекеров принимают одно и то же видео и один и тот же YOLOv9 ONNX или файл детекций. На выходе у каждого `runs/tracked.mp4` и `runs/tracks.csv`. Сравнивать удобно на одном ролике: сколько уникальных ID получилось и как часто номер объекта меняется без причины. MMTracking остаётся отдельным контуром OpenMMLab, его не нужно гонять в этом же простом сравнении.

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
| Трекинг: простой baseline | SORT |
| Трекинг: внешний вид объекта | DeepSORT |
| Трекинг: перекрытия и нелинейное движение | OC-SORT |
| Трекинг: движущаяся камера | BoT-SORT |
| Трекинг: OpenMMLab | MMTracking |
| Pose: модульность | MMPose |
| Pose: real-time | RTMPose |
| Custom keypoints (multi-class) | MMPose Keypoint |
| Custom keypoints (one-class) | Detectron2 Keypoint |

### Если подходят несколько
| Задача | Контейнеры | Чем отличаются |
| --- | --- | --- |
| Вести объект по видео | ByteTrack, SORT, DeepSORT, OC-SORT, BoT-SORT и MMTracking | Первые пять принимают один и тот же YOLOv9 ONNX или файл детекций и нужны для сравнения. SORT — простой baseline. DeepSORT добавляет внешний вид. OC-SORT лучше держит перекрытия. BoT-SORT учитывает движение камеры. MMTracking нужен, когда трекер, детектор и конфиг должны быть из OpenMMLab, включая SOT и VID. |
| Поза человека | RTMPose и MMPose | RTMPose рассчитан на real-time и экспорт в ONNX. MMPose шире: тело, лицо, кисть, животные и смена конфига без отдельного контейнера. |
| Свои точки на детали | MMPose Keypoint и Detectron2 Keypoint | MMPose Keypoint держит несколько классов и произвольное число точек. Detectron2 Keypoint проще, когда класс один. |

## Лицензии
ByteTrack, DeepSORT, OC-SORT и BoT-SORT — MIT. SORT в этом контейнере — своя реализация алгоритма, без GPL-кода `abewley/sort`. MMTracking, MMPose, RTMPose и keypoint-контейнеры — Apache 2.0. Коммерческое использование разрешено.
