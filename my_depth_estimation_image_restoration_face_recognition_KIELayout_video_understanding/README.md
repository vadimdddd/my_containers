# CV Group 3: Depth, Restoration, Face, KIE, Video, Generative
Четырнадцать Docker-контейнеров для depth estimation, restoration, face recognition, KIE/layout, video understanding и генерации изображений.

## Обзор
| # | Модель | Задача | Лицензия | Особенность |
| --- | --- | --- | --- | --- |
| 1 | Depth Anything V2 | Depth estimation | Apache 2.0 | Относительная глубина, 25M–335M |
| 2 | Depth Anything 3 | Depth и поза камеры | Apache 2.0 | Только SMALL, BASE, METRIC-LARGE, MONO-LARGE |
| 3 | ZoeDepth | Metric depth | MIT | Метры с одного кадра, Intel/zoedepth-nyu-kitti |
| 4 | MiDaS | Depth estimation | MIT | Intel ISL, лёгкий |
| 5 | Real-ESRGAN | Restoration | Apache 2.0 | Blind super-resolution |
| 6 | MMagic | Restoration | Apache 2.0 | Полный тулкит |
| 7 | UniFace | Face recognition | MIT | All-in-one: detection + recognition + landmarks |
| 8 | RetinaFace | Face detection | MIT | Только детекция + landmarks |
| 9 | LayoutParser | Layout analysis | Apache 2.0 | Структура документов |
| 10 | Table Transformer | Table recognition | MIT | Microsoft TATR |
| 11 | MMAction2 | Video understanding | Apache 2.0 | OpenMMLab тулкит |
| 12 | VideoMAE | Video understanding | Apache 2.0 | Self-supervised |
| 13 | FLUX.2 [klein] 4B | Text-to-image + editing | Apache 2.0 | Sub-second inference, 8.4 GB VRAM |
| 14 | Stable Diffusion XL | Text-to-image | CreativeML Open RAIL++-M | Максимальная кастомизация |
Face Recognition: почему UniFace, а не InsightFace
Проблема с InsightFace:

Код — MIT, но предобученные модели — non-commercial (тренировочные данные имеют ограничения).

Решение — UniFace:

MIT-лицензия на весь код, включая веса AdaFace/ArcFace/MobileFace.

All-in-one пайплайн: детекция (RetinaFace, SCRFD, YOLOv5Face, YOLOv8Face) + распознавание (AdaFace, ArcFace, MobileFace) + 106-point landmarks + атрибуты (возраст, пол, эмоции).

ONNX Runtime — автоматическое ускорение на CPU/GPU/Apple Silicon.

Готов к production: lightweight, easy to integrate.

Альтернатива SFace:

Apache 2.0, commercial-permissive.

Но: только recognition (эмбеддинги 128-D), нужен отдельный детектор лиц.

Лёгкая (~37MB), быстрая (8.65 ms на Intel CPU).

Подходит, если у тебя уже есть свой детектор.

Итог: Для полного commercial-clean пайплайна (детекция + распознавание + landmarks) — UniFace. Если нужен только recognition и есть свой детектор — SFace.

## UniFace
Лицензия: MIT.

Что это: all-in-one face analysis toolkit: детекция, распознавание, landmarks, возраст/пол/эмоции, anti-spoofing, трекинг, парсинг.

Компоненты:

Детекторы: RetinaFace, SCRFD, YOLOv5Face, YOLOv8Face.

Распознавание: AdaFace, ArcFace, MobileFace, SphereFace.

Landmarks: 106-point.

Атрибуты: возраст, пол, эмоции.

Docker:

```bash
docker build -f uniface_docker -t uniface .

# Детекция + распознавание
docker run ... -v /path/to/images:/workspace/images uniface

# Верификация (сравнение двух лиц)
docker run ... --entrypoint python uniface /workspace/verify.py --img1 a.jpg --img2 b.jpg
```
Когда выбирать: полный face-пайплайн для коммерческого продукта.

## RetinaFace
Лицензия: MIT.

Что это: single-stage face detector с 5 landmarks. Только детекция, без recognition.

Docker:

```bash
docker build -f retinaface_docker -t retinaface .
docker run ... -v /path/to/images:/workspace/images -v /path/to/weights:/workspace/weights retinaface
```
Когда выбирать: если нужна только детекция лиц (без распознавания).

## Depth Anything V2
Лицензия: Apache 2.0.

Что это: SOTA monocular depth estimation 2024. DINOv2 encoder + DPT head. Нативный вход 518×518.

Варианты:

Small: ~25M params, ~40 fps 1080p на 3090.

Base: ~97M params, ~20 fps.

Large: ~335M params, ~8 fps, sharpest edges.

Metric fine-tunes: Indoor (Hypersim, до 20м), Outdoor (Virtual KITTI, до 80м).

Docker:

```bash
docker build -f depth_anything_docker -t depth-anything .
docker run ... -v /path/to/images:/workspace/images -v /path/to/weights:/workspace/weights -e DEPTH_SIZE=small depth-anything
```

## Depth Anything 3

Лицензия: Apache 2.0 только у `DA3-SMALL`, `DA3-BASE`, `DA3METRIC-LARGE` и `DA3MONO-LARGE`. Веса Large, Giant, Nested и сборки 1.1 этих крупных моделей имеют CC BY-NC 4.0, контейнер их не принимает.

`DA3-SMALL` и `DA3-BASE` считают относительную глубину и позу камеры. `MODE=multiview` подаёт все кадры папки как один набор видов. `DA3MONO-LARGE` заточен под относительную глубину одного кадра и небо. `DA3METRIC-LARGE` даёт каноническую метрическую глубину. Метры: `depth * (focal / 300)`. Focal берётся из `FOCAL` или из предсказанных intrinsics, файл `*_meters.npy`. Код контейнера закреплён на коммите `3d835ec1a5802d64a8b8b15f817a1ab54809bfe4` репозитория Depth-Anything-3.

```bash
docker build -f da3_docker -t da3 .
docker run --rm --gpus all --shm-size=8g \
  -v /path/to/images:/workspace/images \
  -v /path/to/runs:/workspace/runs \
  -v /path/to/weights:/workspace/weights \
  -e MODEL_ID=depth-anything/DA3-SMALL \
  da3
```

## ZoeDepth
Лицензия: MIT на код `isl-org/ZoeDepth` и на веса `Intel/zoedepth-nyu-kitti`.

Пишет глубину в метрах: `<stem>_depth.npy` и цветной PNG. MoGe и Metric3D v2 сюда не входят: у опубликованных весов нет MIT или Apache 2.0.

```bash
docker build -f zoedepth_docker -t zoedepth .
docker run --rm --gpus all --shm-size=8g \
  -v /path/to/images:/workspace/images \
  -v /path/to/runs:/workspace/runs \
  -v /path/to/weights:/workspace/weights \
  zoedepth
```

## MiDaS
Лицензия: MIT.

Что это: классический depth estimator от Intel ISL. DPT head + Swin/BEiT backbone.

Варианты:

dpt-swinv2-tiny-256: ~60 fps 1080p, минимум VRAM.

dpt-beit-large-512: ~6 fps, best quality.

Docker:

```bash
docker build -f midas_docker -t midas .
docker run ... -v /path/to/images:/workspace/images -v /path/to/weights:/workspace/weights -e DEPTH_SIZE=tiny midas
```

## Real-ESRGAN
Лицензия: Apache 2.0 (MMagic).

Что это: blind super-resolution для real-world изображений. Обучен на синтетических деградациях. RRDB generator + U-Net discriminator.

Docker:

```bash
docker build -f real_esrgan_docker -t real-esrgan .
docker run ... -v /path/to/images:/workspace/images -v /path/to/weights:/workspace/weights -e INPUT_DIR=/workspace/images -e OUTPUT_DIR=/workspace/runs real-esrgan
```

## MMagic
Лицензия: Apache 2.0.

Что это: OpenMMLab тулкит для restoration, generation, matting. Поддерживает Real-ESRGAN, ESRGAN, BasicVSR, StyleGAN и др.

Docker:

```bash
docker build -f mmagic_docker -t mmagic .
docker run ... -v /path/to/images:/workspace/images -v /path/to/weights:/workspace/weights mmagic
```

## LayoutParser
Лицензия: Apache 2.0.

Что это: документ layout analysis. Определяет блоки: Text, Title, List, Table, Figure.

Docker:

```bash
docker build -f layoutparser_docker -t layoutparser .
docker run ... -v /path/to/images:/workspace/images layoutparser
```

## Table Transformer
Лицензия: MIT.

Что это: Microsoft TATR — detection + structure recognition таблиц.

Docker:

```bash
docker build -f table_transformer_docker -t table-transformer .
docker run ... -v /path/to/images:/workspace/images -v /path/to/weights:/workspace/weights table-transformer
```

## MMAction2
Лицензия: Apache 2.0.

Что это: OpenMMLab тулкит для video understanding: action recognition, temporal detection, spatio-temporal detection.

Модели: VideoMAE, MViT V2, UniFormer, TSN, TSM, SlowFast.

Docker:

```bash
docker build -f mmaction2_docker -t mmaction2 .
docker run ... -v /path/to/videos:/workspace/videos -v /path/to/weights:/workspace/weights mmaction2
```

## VideoMAE
Лицензия: Apache 2.0.

Что это: masked autoencoder для видео. Входит в MMAction2.

Docker:

```bash
docker build -f videomae_docker -t videomae .
docker run ... -v /path/to/videos:/workspace/videos -v /path/to/weights:/workspace/weights videomae
```

## FLUX.2 [klein] 4B
Лицензия: Apache 2.0 — коммерчески чистая, включая выходные изображения.

Что это: самая быстрая и компактная модель из семейства FLUX. 4B параметров, rectified flow transformer. Генерация + редактирование в одной архитектуре.

Ключевые цифры:

Sub-second inference (~0.3s на GB200, ~1.2s на RTX 5090).

VRAM: 8.4 GB — работает на RTX 3090/4070.

Полная модель: ~13 GB VRAM.

Docker:

```bash
docker build -f flux_docker -t flux-klein .

# Text-to-image (distilled, 4 steps)
docker run -it --rm --gpus all --shm-size=8g \
    -v $(pwd)/runs:/workspace/runs \
    -v $(pwd)/logs:/workspace/logs \
    -v $(pwd)/../weights:/workspace/weights \
    flux-klein \
        --prompt "Industrial steel surface with defect, macro photography" \
        --steps 4 --guidance 1.0 \
        --output /workspace/runs/flux_defect.png

# Image editing
docker run -it --rm --gpus all --shm-size=8g \
    -v $(pwd)/images:/workspace/images \
    -v $(pwd)/runs:/workspace/runs \
    -v $(pwd)/../weights:/workspace/weights \
    --entrypoint python flux-klein /workspace/edit.py \
        --prompt "Remove the defect, restore clean metal surface" \
        --image /workspace/images/defect.jpg
```
Когда выбирать:

Быстрая генерация + редактирование.

Коммерческий продукт (Apache 2.0).

Sub-second latency.

Image-to-image задачи (удаление дефектов, inpainting).

## Stable Diffusion XL
Лицензия: CreativeML Open RAIL++-M — коммерчески разрешена с ограничениями (запрещено генерировать незаконный/вредоносный контент).

Что это: самая кастомизируемая open-source модель. LoRA, ControlNet, Inpainting, тысячи community-моделей. SDXL base + refiner ensemble даёт значительно лучшее качество, чем SD 1.5/2.1.

Docker:

```bash
docker build -f stable_diffusion_docker -t sdxl .

docker run -it --rm --gpus all --shm-size=8g \
    -v $(pwd)/runs:/workspace/runs \
    -v $(pwd)/logs:/workspace/logs \
    -v $(pwd)/../weights:/workspace/weights \
    sdxl \
        --prompt "Industrial defect on steel surface, macro, high detail" \
        --steps 40 \
        --output /workspace/runs/sdxl_defect.png
```
Когда выбирать:

Кастомизация (LoRA/ControlNet).

Эксперименты с промптами.

Community-модели (fine-tunes под конкретные домены).

Когда нужен ControlNet для точного контроля композиции.

## Какую модель выбирать
| Задача | Рекомендация |
| --- | --- |
| Depth: один кадр, относительная карта | Depth Anything 3 MONO-LARGE или Depth Anything V2 Large |
| Depth: скорость | Depth Anything 3 SMALL или Depth Anything V2 Small |
| Depth: несколько кадров и поза камеры | Depth Anything 3 SMALL или BASE, `MODE=multiview` |
| Depth: метры | Depth Anything 3 METRIC-LARGE; у V2 есть отдельные indoor/outdoor чекпоинты |
| Depth: минимум VRAM | MiDaS tiny |
| Restoration: real-world | Real-ESRGAN |
| Restoration: полный тулкит | MMagic |
| Face: полный пайплайн (коммерция) | UniFace |
| Face: только детекция | RetinaFace |
| Face: только recognition (свой детектор) | SFace (OpenCV Zoo) |
| Layout analysis | LayoutParser |
| Table recognition | Table Transformer |
| Video: OpenMMLab | MMAction2 |
| Video: self-supervised | VideoMAE |
| Text-to-image: коммерция + скорость | FLUX.2 [klein] 4B |
| Text-to-image: кастомизация | Stable Diffusion XL |
| Image editing | FLUX.2 [klein] 4B |
| Аугментация через генерацию | FLUX.2 [klein] 4B или SDXL |

### Если подходят несколько
| Задача | Контейнеры | Чем отличаются |
| --- | --- | --- |
| Относительная глубина одного кадра | DA3 MONO-LARGE, DA3 SMALL, Depth Anything V2, MiDaS | MONO-LARGE даёт более ровную геометрию одного кадра и отдельно помечает небо. DA3 SMALL быстрее и умеет позу. V2 Large резче на краях среди чекпоинтов V2. MiDaS tiny берут, когда памяти мало. |
| Несколько видов одной сцены | DA3 SMALL и DA3 BASE | Оба оценивают глубину вместе с позой камеры. BASE чуть крупнее SMALL. METRIC и MONO для набора видов не предназначены. |
| Глубина в метрах | DA3 METRIC-LARGE, Depth Anything V2 Metric и ZoeDepth | DA3 переводит каноническую глубину в метры через focal/300. У V2 indoor-чекпоинт обучен до 20 м, outdoor — до 80 м, без фокусного расстояния. ZoeDepth сразу пишет метры, лицензия весов MIT. |
| Почистить кадр | Real-ESRGAN и MMagic | Real-ESRGAN — один готовый blind super-resolution. MMagic нужен, когда кроме ESRGAN требуются другие реставраторы, в том числе видео BasicVSR. |
| Лицо | UniFace и RetinaFace | UniFace находит лицо, узнаёт человека и ставит точки. RetinaFace только находит лицо и 5 точек. |
| Страница документа | LayoutParser, Table Transformer, PaddleOCR-VL | LayoutParser делит страницу на текст, таблицу и рисунок. Table Transformer размечает ячейки. PaddleOCR-VL читает страницу целиком в Markdown. |
| Ролик | MMAction2 и VideoMAE | MMAction2 — готовые конфиги классификации действия. VideoMAE даёт self-supervised признаки, если меток мало. |
| Картинка по тексту | FLUX.2 klein 4B и SDXL | FLUX.2 быстрее и умеет правку кадра, лицензия Apache 2.0. SDXL тяжелее, зато больше готовых адаптеров и ControlNet. Лицензия SDXL — CreativeML Open RAIL++-M. |

Лицензии (сводка)
| Модель | Лицензия | Коммерческое использование |
| --- | --- | --- |
| Depth Anything V2 | Apache 2.0 | ✅ Да |
| Depth Anything 3, четыре чекпоинта Apache | Apache 2.0 | ✅ Да |
| ZoeDepth | MIT | ✅ Да |
| MiDaS | MIT | ✅ Да |
| Real-ESRGAN | Apache 2.0 | ✅ Да |
| MMagic | Apache 2.0 | ✅ Да |
| UniFace | MIT | ✅ Да |
| RetinaFace | MIT | ✅ Да |
| SFace (OpenCV Zoo) | Apache 2.0 | ✅ Да |
| LayoutParser | Apache 2.0 | ✅ Да |
| Table Transformer | MIT | ✅ Да |
| MMAction2 | Apache 2.0 | ✅ Да |
| VideoMAE | Apache 2.0 | ✅ Да |
| FLUX.2 [klein] 4B | Apache 2.0 | ✅ Да |
| Stable Diffusion XL | CreativeML Open RAIL++-M | ✅ Да (с ограничениями) |
Все модели в этой группе — commercial-clean (с учётом ограничений Stable Diffusion на вредоносный контент).
