# CV Pipeline: полная коллекция Docker-контейнеров для Computer Vision
61 Docker-контейнеров для Computer Vision. В коллекцию попадает модель, только если и код, и веса, которые скачивает контейнер, разрешают коммерческую разработку без раскрытия своего кода: MIT или Apache 2.0. Два исключения названы в таблице лицензий: SDXL (CreativeML Open RAIL++-M, коммерция с запретом вредоносного контента) и TensorRT (бесплатная лицензия NVIDIA, только GPU NVIDIA). Большинство контейнеров обучает модель на своих данных и отдаёт ONNX. Florence-2, Qwen3-VL, MM-Grounding-DINO, OWLv2, SAM 2, EfficientSAM, RF-DETR-Seg, SigLIP 2, DINOv2, PaddleOCR-VL, Depth Anything 3 и ZoeDepth запускают готовые веса. MMRotate стартует с готовых весов OpenMMLab на повёрнутых рамках DOTA и дообучается на свои классы, если задан TRAIN_CONFIG. MM-Grounding-DINO дообучается так же.

## Содержание

- Какую модель брать
- Быстрый обзор
- Структура репозитория
- Что в каждой папке
- Общие требования
- Быстрый старт
- Проверка репозитория
- Общие принципы
- Правило отбора
- Лицензии

## Какую модель брать

Этот раздел читается первым. Сформулируй задачу своими словами и найди ближайшую строку. В строке контейнер, лицензия и почему он подходит. Если задача состоит из частей, бери по контейнеру на часть: например детекция фразы, потом маска по рамке, потом поиск похожих кадров.

Правило отбора одно. В репозиторий входит модель, у которой и код, и скачиваемые веса разрешают коммерческую разработку без раскрытия своего кода. Это MIT и Apache 2.0. Закрытый API, GPL, AGPL и веса с пометкой non-commercial сюда не кладутся, даже если качество выше.

| Задача | Контейнер | Лицензия | Почему этот |
|---|---|---|---|
| Объекты известных классов, нужна скорость | `my_detectors/yolov9_docker`, `my_detectors/mmdet_yolox_docker` | MIT / Apache 2.0 | One-stage. Свой датасет, на выходе ONNX. |
| Максимальное качество рамок на своих классах | `my_detectors/rfdetr_docker` | Apache 2.0 | DETR без NMS. Брать, когда кадры можно обрабатывать не в реальном времени. |
| Мелкие объекты и точная рамка | `my_detectors/double_head_docker`, `my_detectors/cascade_rcnn_docker`, `my_detectors/faster_rcnn_docker` | Apache 2.0 | Two-stage. Cascade уточняет рамку тремя порогами IoU. |
| Объект по текстовому описанию, без обучения классов | `my_detectors/mm_grounding_dino_docker`, `my_detectors/owlv2_docker` | Apache 2.0 | MM-Grounding-DINO и OWLv2. Фраза вроде «красная задвижка» вместо списка классов. |
| Объекты под углом: аэрофото, строки, детали | `my_detectors/mmrotate_docker` | Apache 2.0 | Повёрнутый прямоугольник. Осевые детекторы такую рамку режут. |
| 3D, LiDAR, KITTI | `my_detectors/mmdetection3d_docker` | Apache 2.0 | Облако точек и мультимодальные конфиги OpenMMLab. |
| Каждый пиксель известного класса | `my_segmentators/deeplabv3plus_docker`, `my_segmentators/segformer_docker`, `my_segmentators/mask2former_docker` | Apache 2.0 | Semantic. Нужна разметка масок. Mask2Former ещё и instance. |
| Сегментация в реальном времени | `my_segmentators/pidnet_docker` | Apache 2.0 | Скорость важнее максимального mIoU. |
| Мало данных, медицина на 2D | `my_segmentators/unet_docker` | Apache 2.0 | Лёгкий encoder-decoder. |
| Отдельные экземпляры с маской | `my_segmentators/detectron2_maskrcnn_docker`, `my_segmentators/rfdetr_seg_docker` | Apache 2.0 | Mask R-CNN учится на своих полигонах. RF-DETR-Seg сразу работает на классах COCO, размер от Nano до 2XL. |
| Маска по точке или рамке | `my_segmentators/sam2_docker`, `my_segmentators/efficientsam_docker` | Apache 2.0 | SAM 2 ведёт маску ещё и по видео. EfficientSAM-Ti легче и работает по одному кадру. Свои классы оба не учат. |
| Медицинский объём DICOM или NIfTI | `my_segmentators/monai_docker` | Apache 2.0 | 3D-сегментация. Для обычного промышленного 2D не нужен. |
| Подпись кадра, OCR, детекция и grounding одним промптом | `my_vlm/florence2_docker` | MIT | Florence-2. Один чекпоинт на несколько задач, свой список классов не обязателен. |
| Вопрос по кадру своими словами | `my_vlm/qwen3vl_docker` | Apache 2.0 | Qwen3-VL отвечает текстом. 2B по умолчанию, 8B через `MODEL_ID`. |
| Страница в Markdown: макет, таблицы, формулы | `my_recognizers/paddleocr_vl_docker` | Apache 2.0 | PaddleOCR-VL-1.8. Сохраняет порядок чтения. |
| Сплошной текст документа | `my_recognizers/lightonocr_docker` | Apache 2.0 | LightOnOCR читает страницу одной моделью, без отдельного разбора макета. |
| Промышленный OCR, много языков, дальше ONNX | `my_recognizers/paddleocr_docker`, `my_recognizers/rapidocr_docker` | Apache 2.0 | Один и тот же пайплайн: детектор текста плюс распознаватель. PaddleOCR учит и экспортирует. RapidOCR сразу считает на готовых ONNX из `weights/rapidocr`. |
| Свой CRNN, SAR, модульный OCR | `my_recognizers/mmocr_docker` | Apache 2.0 | Тот же конструктор, что у MMDetection, но для текста. |
| Класс по папкам с примерами | `my_classification_anomaly_detection/timm_docker` | Apache 2.0 | Быстрый прототип на 800+ архитектурах. |
| Класс по названию, без обучающих картинок | `my_vlm/siglip2_docker` | Apache 2.0 | SigLIP 2 сравнивает кадр с текстовыми метками. |
| Найти похожий кадр | `my_vlm/siglip2_docker`, `my_classification_anomaly_detection/dinov2_docker` | Apache 2.0 | Режим `MODE=search`. SigLIP 2 сравнивает ещё и с текстом. DINOv2 ищет по визуальному сходству без текстовых меток. |
| Брак, когда дефекты почти не размечены | `my_classification_anomaly_detection/anomalib_docker`, `patchcore_docker` | Apache 2.0 | Обучение на нормальных кадрах. |
| Картинки заданного класса для аугментации | `my_classification_anomaly_detection/biggan_docker`, `my_depth_estimation_image_restoration_face_recognition_KIELayout_video_understanding/flux_docker` | MIT / Apache 2.0 | BigGAN по номеру класса. FLUX.2 klein 4B по тексту, Apache 2.0. |
| Объект от кадра к кадру | `bytetrack_docker`, `sort_docker`, `deepsort_docker`, `ocsort_docker`, `botsort_docker` | MIT, SORT свой код | Один и тот же YOLOv9 ONNX или файл детекций, разные трекеры для сравнения. |
| Поза человека в реальном времени | `my_tracking_pose_estimation_keypoint_detection/rtmpose_docker` | Apache 2.0 | Если нужна модульность OpenMMLab, бери `mmpose_docker`. |
| Свои точки на детали | `my_tracking_pose_estimation_keypoint_detection/mmpose_keypoint_docker` | Apache 2.0 | Число точек задаётся. Detectron2 keypoint только для одного класса. |
| Глубина по одному кадру | `.../da3_docker`, `.../depth_anything_docker` | Apache 2.0 | DA3 MONO-LARGE для геометрии кадра. V2 Large, если нужен уже привычный чекпоинт V2. MiDaS — запас при малой памяти. |
| Глубина нескольких видов и поза камеры | `.../da3_docker` | Apache 2.0 | `MODEL_ID` DA3-SMALL или DA3-BASE, `MODE=multiview`. |
| Глубина в метрах | `.../da3_docker`, `.../depth_anything_docker`, `.../zoedepth_docker` | Apache 2.0 / MIT | DA3METRIC-LARGE переводит глубину через focal/300. У V2 отдельные indoor и outdoor чекпоинты. ZoeDepth сразу пишет метры, код и веса MIT. |
| Увеличить или почистить реальный кадр | `.../real_esrgan_docker` | Apache 2.0 | Blind super-resolution. |
| Лицо: найти, узнать, точки | `.../uniface_docker` | MIT | Веса тоже MIT. InsightFace в коллекцию не входит: у весов некоммерческие условия. |
| Только найти лицо | `.../retinaface_docker` | MIT | Без распознавания личности. |
| Блоки документа: текст, таблица, рисунок | `.../layoutparser_docker` | Apache 2.0 | Макет страницы. |
| Структура таблицы | `.../table_transformer_docker` | MIT | Отдельные ячейки и ряды. |
| Действие на видео | `.../mmaction2_docker`, `.../videomae_docker` | Apache 2.0 | Классификация ролика и self-supervised признаки. |
| Ускорить уже готовый ONNX на NVIDIA | `my_optimization/tensorrt_docker` | NVIDIA SLA, бесплатно | Ставится после любого контейнера, который отдал ONNX. |

Папка `my_depth_estimation_image_restoration_face_recognition_KIELayout_video_understanding` в таблице сокращена до `.../`.

### Когда на одну задачу есть несколько контейнеров

Детекторы. Для скорости на своих классах есть YOLOv9 и YOLOX: первый — отдельный стек MIT, второй живёт в MMDetection. Для качества рамки RF-DETR Large точнее Medium, а D-FINE берут на edge. Мелкий объект лучше закрывают Double Head и Cascade: первый разделяет класс и рамку, второй трижды уточняет IoU. MMDetection Faster R-CNN принимает LabelMe, Detectron2 удобнее править в PyTorch. Фразу ищут MM-Grounding-DINO и OWLv2: первый держит стек OpenMMLab, второй — готовый transformers-чекпоинт. Повёрнутый объект — только MMRotate.

Сегментаторы. Пиксели своего класса: PIDNet для FPS, DeepLabV3+ для границы, Mask2Former и SegFormer для сложной сцены, U-Net для малой выборки. Экземпляры: Mask R-CNN учится на своих полигонах, RF-DETR-Seg сразу работает на COCO, SAM 2 вырезает то, что показали точкой, и ведёт маску по видео, EfficientSAM-Ti делает ту же подсказку на одном кадре легче.

Текст. PaddleOCR-VL собирает страницу в Markdown. LightOnOCR отдаёт сплошной текст. PaddleOCR и RapidOCR — промышленный det+rec: первый учит и экспортирует, второй считает готовые ONNX. Вопрос по странице задают Qwen3-VL.

VLM. Florence-2 закрывает подпись, OCR и grounding служебным промптом. Qwen3-VL отвечает на свободный вопрос. SigLIP 2 выбирает класс по названию и ищет похожий кадр.

Глубина. DA3 SMALL быстрее и умеет несколько видов. DA3 MONO-LARGE точнее на одном кадре. DA3METRIC-LARGE даёт метры через фокус. ZoeDepth пишет метры напрямую. Depth Anything V2 остаётся рабочим вариантом, у него свои metric indoor/outdoor. MiDaS легче всех.

Классификация и брак. timm быстрее для прототипа, MMPretrain — если нужен стек OpenMMLab. DINOv2 даёт визуальный эмбеддинг без текстовых меток. Брак по нормальным кадрам: Anomalib как готовый контур, отдельный PatchCore если алгоритм нужно править.

Трекинг и поза. ByteTrack, SORT, DeepSORT, OC-SORT и BoT-SORT берут один и тот же YOLOv9 ONNX или файл детекций, чтобы их можно было сравнить. RTMPose быстрее для позы человека, MMPose шире по типам точек.


### Контейнеры, добавленные позже

Эти контейнеры расширяют набор задач. Florence-2, MM-Grounding-DINO, SAM 2, MMRotate и SigLIP 2 появились первыми. Затем добавлены Qwen3-VL, PaddleOCR-VL, RF-DETR-Seg и Depth Anything 3. Прежние детекторы и сегментаторы умеют только то, чему их обучили на своём списке классов.

**Florence-2** (`my_vlm/florence2_docker`, MIT). Подпись кадра, подробная подпись, OCR, OCR с областями, детекция объектов и grounding фразы. Переменная `TASK`: `caption`, `detailed_caption`, `ocr`, `od`, `grounding`. Для grounding задай `TEXT` с фразой. `MODEL_ID=microsoft/Florence-2-large`, если хватает памяти, иначе base.

```bash
cd my_vlm
docker build -f florence2_docker -t florence2 .
docker run --rm --gpus all --shm-size=8g \
  -v /path/to/images:/workspace/images \
  -v /path/to/runs:/workspace/runs \
  -v /path/to/weights:/workspace/weights \
  -e TASK=ocr \
  florence2
```

**MM-Grounding-DINO** (`my_detectors/mm_grounding_dino_docker`, Apache 2.0). Находит объекты по тексту на весах OpenMMLab. Файл весов IDEA Research `groundingdino_swint_ogc.pth` контейнер не качает: автор не подтвердил, что эти веса покрыты Apache для коммерческого инференса. `TEXTS` пишется через запятую или точку: `scratch, red valve`.

```bash
cd my_detectors
docker build -f mm_grounding_dino_docker -t mm-grounding-dino .
docker run --rm --gpus all --shm-size=8g \
  -v /path/to/images:/workspace/images \
  -v /path/to/runs:/workspace/runs \
  -v /path/to/weights:/workspace/weights \
  -e TEXTS="scratch, red valve" \
  mm-grounding-dino
```

**SAM 2** (`my_segmentators/sam2_docker`, Apache 2.0). Вырезает объект, который показали точкой или рамкой, и ведёт эту маску по видео. Свои классы не учит. `POINTS="100,200"` и `POINT_LABELS="1"`, либо `BOX="10,20,300,400"`. Видеофайл в `INPUT` идёт в видеопредиктор. По умолчанию `facebook/sam2.1-hiera-small`.

```bash
cd my_segmentators
docker build -f sam2_docker -t sam2 .
docker run --rm --gpus all --shm-size=8g \
  -v /path/to/images:/workspace/images \
  -v /path/to/runs:/workspace/runs \
  -v /path/to/weights:/workspace/weights \
  -e POINTS="320,240" -e POINT_LABELS="1" \
  sam2
```

**MMRotate** (`my_detectors/mmrotate_docker`, Apache 2.0). Повёрнутые рамки. Стартовые веса OpenMMLab Rotated RTMDet-S на DOTA. OBB из Ultralytics не используется: у того стека AGPL-3.0. Дообучение: `MODE=train` и `TRAIN_CONFIG` на свой конфиг MMRotate.

```bash
cd my_detectors
docker build -f mmrotate_docker -t mmrotate .
docker run --rm --gpus all --shm-size=8g \
  -v /path/to/images:/workspace/images \
  -v /path/to/runs:/workspace/runs \
  -v /path/to/weights:/workspace/weights \
  mmrotate
```

**SigLIP 2** (`my_vlm/siglip2_docker`, Apache 2.0). Три режима. `MODE=zeroshot` и `LABELS="ok,defect,joint"` выбирает название без обучающей выборки. `MODE=embed` пишет вектор кадра. `MODE=search` сравнивает кадры из `INPUT` с кадрами из `QUERIES`. Веса `google/siglip2-base-patch16-224`.

```bash
cd my_vlm
docker build -f siglip2_docker -t siglip2 .
docker run --rm --gpus all --shm-size=8g \
  -v /path/to/images:/workspace/images \
  -v /path/to/runs:/workspace/runs \
  -v /path/to/weights:/workspace/weights \
  -e MODE=zeroshot -e LABELS="ok,defect,joint" \
  siglip2
```

**Qwen3-VL** (`my_vlm/qwen3vl_docker`, Apache 2.0). Свободный вопрос по кадру. `PROMPT` задаёт вопрос. По умолчанию `Qwen/Qwen3-VL-2B-Instruct`. Для 8B: `MODEL_ID=Qwen/Qwen3-VL-8B-Instruct`.

```bash
cd my_vlm
docker build -f qwen3vl_docker -t qwen3vl .
docker run --rm --gpus all --shm-size=8g \
  -v /path/to/images:/workspace/images \
  -v /path/to/runs:/workspace/runs \
  -v /path/to/weights:/workspace/weights \
  -e PROMPT="Что лежит слева от станка?" \
  qwen3vl
```

**PaddleOCR-VL** (`my_recognizers/paddleocr_vl_docker`, Apache 2.0). Разбор страницы в Markdown и JSON: макет, порядок чтения, таблицы, формулы. По умолчанию `PIPELINE_VERSION=v1.8`.

```bash
cd my_recognizers
docker build -f paddleocr_vl_docker -t paddleocr-vl .
docker run --rm --gpus all --shm-size=8g \
  -v /path/to/images:/workspace/images \
  -v /path/to/runs:/workspace/runs \
  -v /path/to/weights:/workspace/weights \
  paddleocr-vl
```

**RF-DETR-Seg** (`my_segmentators/rfdetr_seg_docker`, Apache 2.0). Маски экземпляров классов COCO. `MODEL_SIZE`: `nano`, `small`, `medium`, `large`, `xlarge`, `2xlarge`. Свой чекпоинт: `WEIGHTS`.

```bash
cd my_segmentators
docker build -f rfdetr_seg_docker -t rfdetr-seg .
docker run --rm --gpus all --shm-size=8g \
  -v /path/to/images:/workspace/images \
  -v /path/to/runs:/workspace/runs \
  -v /path/to/weights:/workspace/weights \
  -e MODEL_SIZE=nano \
  rfdetr-seg
```

**DINOv2** (`my_classification_anomaly_detection/dinov2_docker`, Apache 2.0). Визуальный эмбеддинг кадра. `MODE=embed` пишет векторы, `MODE=search` ищет похожие кадры из `QUERIES`. Веса `facebook/dinov2-base`. DINOv3 в коллекцию не входит.

```bash
cd my_classification_anomaly_detection
docker build -f dinov2_docker -t dinov2 .
docker run --rm --gpus all --shm-size=8g \
  -v /path/to/images:/workspace/images \
  -v /path/to/queries:/workspace/queries \
  -v /path/to/runs:/workspace/runs \
  -v /path/to/weights:/workspace/weights \
  -e MODE=search \
  dinov2
```

**OWLv2** (`my_detectors/owlv2_docker`, Apache 2.0). Рамки по списку фраз без своего обучения. `TEXTS="scratch, red valve"`. Веса `google/owlv2-base-patch16-ensemble`.

```bash
cd my_detectors
docker build -f owlv2_docker -t owlv2 .
docker run --rm --gpus all --shm-size=8g \
  -v /path/to/images:/workspace/images \
  -v /path/to/runs:/workspace/runs \
  -v /path/to/weights:/workspace/weights \
  -e TEXTS="scratch, red valve" \
  owlv2
```

**EfficientSAM** (`my_segmentators/efficientsam_docker`, Apache 2.0). Маска по точке или рамке на одном кадре. Легче SAM 2: чекпоинт `efficient_sam_vitt.pt`. Видео ведёт SAM 2.

```bash
cd my_segmentators
docker build -f efficientsam_docker -t efficientsam .
docker run --rm --gpus all --shm-size=8g \
  -v /path/to/images:/workspace/images \
  -v /path/to/runs:/workspace/runs \
  -v /path/to/weights:/workspace/weights \
  -e POINTS="320,240" -e POINT_LABELS="1" \
  efficientsam
```

**ZoeDepth** (`.../zoedepth_docker`, MIT). Метрическая глубина в метрах. Веса `Intel/zoedepth-nyu-kitti`. MoGe и Metric3D v2 не добавлены: опубликованные веса не MIT и не Apache 2.0.

```bash
cd my_depth_estimation_image_restoration_face_recognition_KIELayout_video_understanding
docker build -f zoedepth_docker -t zoedepth .
docker run --rm --gpus all --shm-size=8g \
  -v /path/to/images:/workspace/images \
  -v /path/to/runs:/workspace/runs \
  -v /path/to/weights:/workspace/weights \
  zoedepth
```

**Depth Anything 3** (`.../da3_docker`, Apache 2.0). По умолчанию `depth-anything/DA3-SMALL`. Другие разрешённые чекпоинты: `DA3-BASE`, `DA3METRIC-LARGE`, `DA3MONO-LARGE`. Несколько видов: `MODE=multiview`.

```bash
cd my_depth_estimation_image_restoration_face_recognition_KIELayout_video_understanding
docker build -f da3_docker -t da3 .
docker run --rm --gpus all --shm-size=8g \
  -v /path/to/images:/workspace/images \
  -v /path/to/runs:/workspace/runs \
  -v /path/to/weights:/workspace/weights \
  da3
```

Веса лежат на диске в `weights/` и в git не входят. В репозитории только ссылки: `weights/SOURCES.md` и `SOURCES.txt` в каждой папке. Контейнер сначала берёт уже скачанный файл, и только если его нет, качает модель сам. Учебные контейнеры OpenMMLab и PaddleOCR при смонтированном `weights/` стартуют с локального чекпоинта. `LOAD_FROM=none` запускает обучение без него. RapidOCR читает ONNX из `weights/rapidocr` и сам их не скачивает.

## Быстрый обзор
| Папка | Задача | Контейнеров | Ключевые модели |
| --- | --- | --- | --- |
| `my_detectors` | Детекция объектов (2D, 3D, текст, угол) | 12 | YOLOv9, RF-DETR, D-FINE, MMDet, MMDet3D, Faster/Cascade/Double Head, MM-Grounding-DINO, OWLv2, MMRotate |
| `my_segmentators` | Семантическая, instance и маска по подсказке | 10 | DeepLabV3+, U-Net, SegFormer, PIDNet, Mask2Former, Mask R-CNN, MONAI, SAM 2, EfficientSAM, RF-DETR-Seg |
| `my_recognizers` | Распознавание текста (OCR) | 5 | LightOnOCR, PaddleOCR, PaddleOCR-VL, RapidOCR, MMOCR |
| `my_classification_...` | Классификация, anomaly detection, GAN | 6 | timm, MMPretrain, DINOv2, Anomalib, PatchCore, BigGAN |
| `my_tracking_pose_...` | Трекинг, pose, keypoints | 10 | ByteTrack, SORT, DeepSORT, OC-SORT, BoT-SORT, MMTracking, MMPose, RTMPose, (MMPose, Detectron2)-Keypoint |
| `my_depth_estimation...` | Depth, restoration, face, docs, видео, генерация | 14 | Depth Anything 3, Depth Anything V2, ZoeDepth, MiDaS, Real-ESRGAN, MMagic, UniFace, RetinaFace, LayoutParser, Table Transformer, MMAction2, VideoMAE, FLUX.2 klein 4B, SDXL |
| `my_vlm` | Промпт по кадру и поиск похожего | 3 | Florence-2, Qwen3-VL, SigLIP 2 |
| `my_optimization` | Оптимизация инференса | 1 | TensorRT 10.x |
Итого: 61 контейнеров. Имя файла образа совпадает с аргументом `-f`, расширения нет: `docker build -f yolov9_docker`.

## Структура репозитория
```text
├── my_detectors/
│   ├── yolov9_docker
│   ├── rfdetr_docker
│   ├── dfine_docker
│   ├── mmdet_yolox_docker
│   ├── mmdetection3d_docker
│   ├── detectron2_docker
│   ├── faster_rcnn_docker
│   ├── cascade_rcnn_docker
│   ├── double_head_docker
│   ├── mm_grounding_dino_docker
│   ├── owlv2_docker
│   ├── mmrotate_docker
│   ├── prepare_sys
│   └── README.md
│
├── my_segmentators/
│   ├── deeplabv3plus_docker
│   ├── unet_docker
│   ├── segformer_docker
│   ├── pidnet_docker
│   ├── mask2former_docker
│   ├── detectron2_maskrcnn_docker
│   ├── monai_docker
│   ├── sam2_docker
│   ├── efficientsam_docker
│   ├── rfdetr_seg_docker
│   └── README.md
│
├── my_recognizers/
│   ├── lightonocr_docker
│   ├── paddleocr_docker
│   ├── rapidocr_docker
│   ├── paddleocr_vl_docker
│   ├── mmocr_docker
│   └── README.md
│
├── my_classification_anomaly_detection/
│   ├── timm_docker
│   ├── mmpretrain_docker
│   ├── dinov2_docker
│   ├── anomalib_docker
│   ├── patchcore_docker
│   ├── biggan_docker
│   └── README.md
│
├── my_tracking_pose_estimation_keypoint_detection/
│   ├── bytetrack_docker
│   ├── sort_docker
│   ├── deepsort_docker
│   ├── ocsort_docker
│   ├── botsort_docker
│   ├── mmtracking_docker
│   ├── mmpose_docker
│   ├── rtmpose_docker
│   ├── mmpose_keypoint_docker
│   ├── detectron2_keypoint_docker
│   └── README.md
│
├── my_depth_estimation_image_restoration_face_recognition_KIELayout_video_understanding/
│   ├── depth_anything_docker
│   ├── da3_docker
│   ├── zoedepth_docker
│   ├── midas_docker
│   ├── real_esrgan_docker
│   ├── mmagic_docker
│   ├── uniface_docker
│   ├── retinaface_docker
│   ├── layoutparser_docker
│   ├── table_transformer_docker
│   ├── mmaction2_docker
│   ├── videomae_docker
│   ├── flux_docker
│   ├── stable_diffusion_docker
│   └── README.md
│
├── my_vlm/
│   ├── florence2_docker
│   ├── qwen3vl_docker
│   ├── siglip2_docker
│   └── README.md
│
├── my_optimization/
│   ├── tensorrt_docker
│   └── README.md
│
├── weights/
│   ├── SOURCES.md             # ссылки, откуда скачивать веса
│   └── rapidocr/              # ONNX PP-OCRv4, v5 и v6, ссылки в SOURCES.txt
│
└── README.md                # этот файл
```

## Что в каждой папке

### my_detectors — детекция объектов (2D и 3D)

Зачем: найти объекты на изображении (bbox + класс).

**Что внутри**

- YOLOv9 (MIT) — классика one-stage, знакомая архитектура.
- RF-DETR (Apache 2.0) — SOTA one-stage DETR без NMS.
- D-FINE (Apache 2.0) — лёгкий one-stage DETR для edge.
- MMDetection (Apache 2.0) — модульный конструктор: перебор backbone/neck/head через env.
- MMDetection3D (Apache 2.0) — 3D-детекция на LiDAR/monocular/multi-modal.
- Detectron2 Faster R-CNN (Apache 2.0) — two-stage с гибким PyTorch-кодом.
- Faster R-CNN в MMDetection (Apache 2.0) — тот же two-stage, но вход LabelMe и экспорт через mmdeploy.
- Cascade R-CNN (Apache 2.0) — три стадии с растущим IoU, точнее рамки.
- Double Head R-CNN (Apache 2.0) — two-stage с раздельными головами (+3.5 AP).
- MM-Grounding-DINO (Apache 2.0) — объект по текстовой фразе, без своего списка классов.
- OWLv2 (Apache 2.0) — те же фразы на готовом чекпоинте transformers.
- MMRotate (Apache 2.0) — повёрнутая рамка для объектов под углом.

**Когда выбирать**

- Real-time → YOLOv9, MMDetection YOLOX-S.
- Максимальное качество → RF-DETR.
- Мелкие объекты → Double Head, Cascade R-CNN, Detectron2 Faster.
- Плотные сцены и точные границы → Cascade R-CNN.
- LabelMe без перебора архитектуры → Faster R-CNN (MMDetection).
- 3D-детекция → MMDetection3D.
- Эксперименты с архитектурой → MMDetection.
- Фраза вместо списка классов → MM-Grounding-DINO или OWLv2.
- Объекты под углом → MMRotate.

### my_segmentators — сегментация

Зачем: классифицировать каждый пиксель (semantic) или различать экземпляры (instance).

**Что внутри**

- DeepLabV3+ (Apache 2.0) — semantic, чёткиe границы (82.1 mIoU).
- U-Net (Apache 2.0) — лёгкий, для малых данных и медицины.
- SegFormer (Apache 2.0) — трансформерный semantic.
- PIDNet (Apache 2.0) — real-time semantic (93 FPS).
- Mask2Former (Apache 2.0) — универсальный (semantic + instance + panoptic).
- Detectron2 Mask R-CNN (Apache 2.0) — instance-сегментация.
- MONAI (Apache 2.0) — медицинская 3D-сегментация (DICOM/NIfTI).
- SAM 2 (Apache 2.0) — маска по точке, рамке или видео, без обучения классов.
- EfficientSAM (Apache 2.0) — лёгкая маска по точке или рамке на одном кадре.
- RF-DETR-Seg (Apache 2.0) — маски экземпляров COCO, размеры Nano–2XL.

**Когда выбирать**

- Real-time → PIDNet.
- Точность → Mask2Former, SegFormer.
- Медицина → U-Net, MONAI.
- Instance → Mask R-CNN.
- Маска по подсказке на видео → SAM 2.
- Маска по подсказке на одном кадре, легче → EfficientSAM.
- Экземпляры COCO без своего обучения → RF-DETR-Seg.

### my_recognizers — распознавание текста (OCR)

Зачем: извлечь текст из изображений документов, сканов, чеков.

**Что внутри**

- LightOnOCR-2-1B (Apache 2.0) — end-to-end VLM, SOTA на OlmOCR-Bench.
- PaddleOCR (Apache 2.0) — традиционный toolkit (детектор + распознаватель), 80+ языков.
- RapidOCR (Apache 2.0) — тот же пайплайн на ONNX Runtime, веса лежат в `weights/rapidocr`.
- PaddleOCR-VL (Apache 2.0) — страница в Markdown: макет, таблицы, формулы.
- MMOCR (Apache 2.0) — модульный конструктор (CRNN/SAR/SEG), word-level метрики.

**Когда выбирать**

- End-to-end документы → LightOnOCR.
- Промышленный OCR, обучение и экспорт → PaddleOCR.
- Промышленный OCR на готовых ONNX → RapidOCR.
- Страница с таблицами и формулами → PaddleOCR-VL.
- Модульность, CRNN → MMOCR.

### my_classification_anomaly_detection — классификация, аномалии, GAN

Зачем: определить класс объекта, найти аномалии, генерировать изображения.

**Что внутри**

- timm (Apache 2.0) — 800+ моделей классификации.
- MMPretrain (Apache 2.0) — классификация от OpenMMLab.
- DINOv2 (Apache 2.0) — визуальный эмбеддинг и поиск похожего кадра.
- Anomalib (Apache 2.0) — anomaly detection, 15+ алгоритмов (PatchCore: 0.980 AUROC).
- PatchCore (Apache 2.0) — standalone-реализация PatchCore.
- BigGAN (MIT) — class-conditional GAN, FID 36.94.

**Когда выбирать**

- Классификация быстро → timm.
- Классификация OpenMMLab → MMPretrain.
- Похожий кадр без текстовых меток → DINOv2.
- Аномалии production → Anomalib.
- Аномалии кастомизация → PatchCore.
- Class-conditional генерация → BigGAN.

### my_tracking_pose_estimation_keypoint_detection — трекинг, pose, keypoints

Зачем: отслеживать объекты во времени, находить ключевые точки тела/объектов.

**Что внутри**

- ByteTrack (MIT) — MOT по YOLOv9 ONNX или файлу детекций.
- SORT — простой baseline на Калмане и IoU, без GPL-кода исходного SORT.
- DeepSORT (MIT) — трекинг с внешним видом объекта.
- OC-SORT (MIT) — устойчивее к перекрытиям и нелинейному движению.
- BoT-SORT (MIT) — компенсация движения камеры, без скачивания ReID-весов.
- MMTracking (Apache 2.0) — модульный MOT/SOT/VID.
- MMPose (Apache 2.0) — pose estimation (body/face/hand/animal).
- RTMPose (Apache 2.0) — real-time multi-person pose.
- MMPose Keypoint (Apache 2.0) — custom keypoints (multi-class).
- Detectron2 Keypoint (Apache 2.0) — keypoint R-CNN (one-class).

**Когда выбирать**

- Трекинг production → ByteTrack.
- Сравнить трекеры на одном видео → SORT, DeepSORT, OC-SORT, BoT-SORT.
- Трекинг OpenMMLab → MMTracking.
- Pose модульность → MMPose.
- Pose real-time → RTMPose.
- Custom keypoints → MMPose Keypoint / Detectron2 Keypoint.

### my_depth_estimation_image_restoration_face_recognition_KIELayout_video_understanding — depth, restoration, face, документы, видео, генерация

Зачем: оценка глубины, восстановление изображений, распознавание лиц, анализ документов, video understanding, генерация.

**Что внутри**

- Depth Anything 3 (Apache 2.0) — глубина, поза камеры, метрический чекпоинт.
- Depth Anything V2 (Apache 2.0) — monocular depth, Small/Base/Large и metric indoor/outdoor.
- ZoeDepth (MIT) — метрическая глубина в метрах с одного кадра.
- MiDaS (MIT) — лёгкий depth estimation.
- Real-ESRGAN (Apache 2.0) — blind super-resolution.
- MMagic (Apache 2.0) — restoration toolkit (ESRGAN, BasicVSR).
- UniFace (MIT) — all-in-one face analysis (детекция + распознавание + landmarks).
- RetinaFace (MIT) — только детекция лиц.
- LayoutParser (Apache 2.0) — документ layout analysis.
- Table Transformer (MIT) — detection + structure recognition таблиц.
- MMAction2 (Apache 2.0) — video understanding.
- VideoMAE (Apache 2.0) — self-supervised видео.
- FLUX.2 [klein] 4B (Apache 2.0) — text-to-image + editing, sub-second.
- Stable Diffusion XL (CreativeML Open RAIL++-M) — максимальная кастомизация.

**Когда выбирать**

- Глубина одного кадра → DA3 MONO-LARGE или Depth Anything V2.
- Несколько видов и поза → DA3 SMALL или BASE.
- Глубина в метрах без фокуса → ZoeDepth.
- Depth легко → MiDaS.
- Restoration real-world → Real-ESRGAN.
- Face полный пайплайн → UniFace.
- Документы layout → LayoutParser.
- Таблицы → Table Transformer.
- Video → MMAction2, VideoMAE.
- Генерация + скорость → FLUX.2 [klein] 4B.
- Генерация + кастомизация → SDXL.

### my_vlm — подпись кадра и поиск похожего

Зачем: понять кадр по тексту или найти похожий кадр без обучения своих классов.

**Что внутри**

- Florence-2 (MIT) — подпись, OCR, детекция и grounding одним чекпоинтом.
- Qwen3-VL (Apache 2.0) — свободный вопрос по кадру, 2B или 8B.
- SigLIP 2 (Apache 2.0) — класс по названию и поиск похожего кадра.

**Когда выбирать**

- Подпись, OCR и grounding → Florence-2.
- Вопрос своими словами → Qwen3-VL.
- Класс без обучающих картинок или поиск похожего → SigLIP 2.

### my_optimization — оптимизация инференса

Зачем: ускорить ONNX-модели на NVIDIA GPU.

**Что внутри**

- TensorRT 10.x (NVIDIA SLA, бесплатно) — компилятор ONNX в engine. 2-5x ускорение.

**Когда выбирать**

- Production deployment ONNX-моделей.
- Latency-critical задачи.
- FP16/INT8 квантизация.

## Общие требования

### GPU и драйверы
Убедись, что nvidia-container-toolkit установлен и GPU доступен Docker'у:

```bash
docker run --gpus all nvidia/cuda:12.6-base nvidia-smi
```
Если команда не выводит таблицу с GPU — внутри контейнера GPU не увидится, и пайплайн упадёт на этапе тренировки.

### Shared memory
Все контейнеры требуют --shm-size=8g минимум. Для 3D-задач (MMDetection3D) и видео — 16g. Без этого DataLoader с num_workers > 0 упадёт с Bus error.

### Диск
Запас свободного места на хосте — минимум 20 GB на датасет + чекпоинты. Для 3D-задач — 50 GB.

### Windows
Порядок установки драйвера, WSL2, Docker Desktop и NVIDIA Container Toolkit: my_detectors/prepare_sys.

## Быстрый старт
```bash
# 1. Подготовка директорий
mkdir -p datasets runs logs work_dirs output

# 2. Выбор папки и модели
cd my_detectors

# 3. Сборка образа (пример для YOLOv9)
docker build -f yolov9_docker -t yolov9-mit .

# 4. Запуск пайплайна
docker run -it --rm --gpus all --shm-size=8g \
    -v $(pwd)/../datasets:/workspace/datasets \
    -v $(pwd)/../runs:/workspace/runs \
    -v $(pwd)/../logs:/workspace/logs \
    -v $(pwd)/../weights:/workspace/weights \
    -e DATASET_CONFIG=/workspace/datasets/mydata.yaml \
    -e RUN_NAME=yolov9-mydata \
    yolov9-mit

# 5. Результат
ls ../logs/plots/                       # графики
ls ../runs/train/yolov9-mydata/weights/ # best.pt и best.onnx
```
Подробности по каждой модели — в README соответствующей папки.

## Проверка репозитория
Локальная проверка читает все 61 Dockerfile, разбирает встроенный Python и смотрит README:

```bash
python scripts/check_repo.py
```

Та же команда запускается на GitHub при каждом push и pull request в workflow `check`. Проверка следит, что Dockerfile в UTF-8, у каждого контейнера свой entrypoint, каждый `git clone` закреплён на SHA, а README не просит вручную дописывать `python /workspace/...` после имени образа.

## Общие принципы

### Единый пайплайн
Учебные контейнеры следуют одной схеме:

```text
convert → train → test .pth → export .onnx → test .onnx → plots
```
convert — конвертация LabelMe/COCO/YOLO в формат модели.
train — обучение с параметрами из env.
test .pth — baseline mAP/mIoU на тестовой выборке.
export .onnx — экспорт для production.
test .onnx — проверка, что экспорт не сломал качество.
plots — графики: training curves, PR-curves (AUC-PR), confusion matrix, confidence profile.

Инференс-контейнеры эту схему не проходят. Они сразу считают кадр или видео на готовых весах: Florence-2, Qwen3-VL, SigLIP 2, OWLv2, MM-Grounding-DINO в режиме поиска, SAM 2, EfficientSAM, RF-DETR-Seg, DINOv2, RapidOCR, PaddleOCR-VL, LightOnOCR, Depth Anything V2/3, ZoeDepth, MiDaS, UniFace, RetinaFace, LayoutParser, Table Transformer, VideoMAE, MMAction2, Real-ESRGAN, MMagic, ByteTrack, SORT, DeepSORT, OC-SORT, BoT-SORT, BigGAN, FLUX и SDXL. RTMPose по умолчанию тоже считает готовые ONNX; обучение включается через `MODE=train`.

### Единая структура логов
```text
logs/
├── 00_pipeline.log      # мастер-лог: все шаги с таймстампами и exit code
├── 01_train.log         # тренировка
├── 02_test_pth.log      # mAP/mIoU .pth
├── 03_export.log        # экспорт в ONNX
├── 04_test_onnx.log     # mAP/mIoU .onnx
└── plots/
    ├── 01_training_curves.png
    ├── 02_pr_curves.png
    ├── 03_confusion_matrix.png
    └── 04_confidence_profile.png
```

Первый файл при проблеме — 00_pipeline.log. Там видно, на каком шаге упало и с каким кодом.

### Единый запуск

```bash
docker run -it --rm --gpus all --shm-size=8g \
    -v $(pwd)/datasets:/workspace/datasets \
    -v $(pwd)/runs:/workspace/runs \
    -v $(pwd)/logs:/workspace/logs \
    -v $(pwd)/weights:/workspace/weights \
    -e <параметры> \
    <image>
```

## Правило отбора

Дальше в репозиторий добавляются только подходы, которые можно ставить в коммерческий продукт без раскрытия своего кода. Проверяются и код, и конкретный файл весов, который качает Dockerfile.

Уже отклонены по этому правилу: Ultralytics YOLO и его OBB (AGPL-3.0), YOLO-World (GPL-3.0), исходные SORT `abewley/sort` и DeepSORT `nwojke/deep_sort` (GPL-3.0), веса InsightFace и SuperPoint (non-commercial), DUSt3R и исходный 3D Gaussian Splatting (non-commercial), FLUX.1-dev и FLUX.2 9B (non-commercial), файл весов IDEA-Research `groundingdino_swint_ogc.pth` (код Apache 2.0, на веса автор не дал подтверждения), DINOv3, SAM 3, веса MoGe `microsoft/moge-2-vitl` (CC BY-NC-SA 4.0) и Metric3D v2 (условия весов не MIT и не Apache 2.0). Открытый аналог Grounding DINO — MM-Grounding-DINO и OWLv2. Метрическая глубина с разрешёнными весами — ZoeDepth, DA3METRIC-LARGE и metric-чекпоинты Depth Anything V2.

## Лицензии
Все 61 контейнеров — commercial-clean. Можно использовать в закрытых коммерческих продуктах без раскрытия кода.

| Тип лицензии | Модели |
| --- | --- |
| **MIT** | YOLOv9, ByteTrack, DeepSORT, OC-SORT, BoT-SORT, MiDaS, ZoeDepth, UniFace, RetinaFace, Table Transformer, BigGAN, Florence-2 |
| **Apache 2.0** | RF-DETR, D-FINE, MMDetection, MMDetection3D, Detectron2 (все), Double Head, DeepLabV3+, U-Net, SegFormer, PIDNet, Mask2Former, MONAI, LightOnOCR, PaddleOCR, RapidOCR, MMOCR, timm, MMPretrain, DINOv2, Anomalib, PatchCore, MMTracking, MMPose, RTMPose, Depth Anything V2, Real-ESRGAN, MMagic, LayoutParser, MMAction2, VideoMAE, FLUX.2 [klein] 4B, MM-Grounding-DINO, OWLv2, MMRotate, SAM 2, EfficientSAM, SigLIP 2, Qwen3-VL, PaddleOCR-VL, RF-DETR-Seg, Depth Anything 3 |
| **CreativeML Open RAIL++-M** | Stable Diffusion XL (коммерчески разрешена с ограничениями) |
| **NVIDIA SLA** | TensorRT (бесплатно, только для NVIDIA GPU) |
