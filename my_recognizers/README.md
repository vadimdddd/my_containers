# CV OCR Pipeline: LightOnOCR / PaddleOCR / PaddleOCR-VL / RapidOCR / MMOCR

Пять Docker-контейнеров для задач распознавания текста с **permissive-лицензиями**.

**Важное деление:**
- **LightOnOCR-2-1B** — end-to-end VLM. На вход картинка, на выход текст.
- **PaddleOCR** — традиционный пайплайн (детектор + распознаватель), со своим обучением.
- **RapidOCR** — тот же пайплайн на ONNX Runtime. Веса уже лежат в `weights/rapidocr`, контейнер их не скачивает.
- **PaddleOCR-VL-1.8** — разбор страницы: макет, порядок чтения, текст, таблицы и формулы.
- **MMOCR** — модульный конструктор (как MMDetection/MMSegmentation).

---

## Содержание

- [Обзор моделей](#обзор-моделей)
- [LightOnOCR-2-1B](#lightonocr-2-1b)
- [PaddleOCR](#paddleocr)
- [RapidOCR](#rapidocr)
- [PaddleOCR-VL](#paddleocr-vl)
- [MMOCR](#mmocr)
- [Какую модель выбирать](#какую-модель-выбирать)
- [Лицензии](#лицензии)

---

## Обзор моделей

| Модель | Тип | Лицензия | Размер | Подход |
|---|---|---|---|---|
| **LightOnOCR-2-1B** | VLM | Apache 2.0 | 1B | End-to-end |
| **PaddleOCR** | Toolkit | Apache 2.0 | ~100MB | Детектор + распознаватель |
| **RapidOCR** | ONNX Runtime | Apache 2.0 | PP-OCRv4/v5/v6 | Тот же пайплайн без Paddle |
| **PaddleOCR-VL-1.8** | Document VLM | Apache 2.0 | 0.96B | Страница целиком: макет, таблицы, формулы |
| **MMOCR** | Toolkit | Apache 2.0 | ~100MB | Модульный конструктор |

---

## LightOnOCR-2-1B

**Лицензия:** Apache 2.0 [citation:1][citation:2][citation:7].

**Что это:** 1B-параметровая end-to-end vision-language модель. Конвертирует изображения документов (PDF, сканы) в чистый текст без хрупких OCR-пайплайнов.

**Ключевые цифры:**
- SOTA на OlmOCR-Bench при размере ~9× меньше конкурентов [citation:7].
- 5.71 страниц/сек на H100 (~493k страниц/день) за <$0.01 за 1000 страниц.
- Скорость: 3.3× быстрее Chandra OCR, 1.7× быстрее OlmOCR, 5× быстрее dots.ocr [citation:7].

**Варианты:** `LightOnOCR-2-1B` (лучший OCR), `-bbox` (bounding boxes), `-base` (для файн-тюнинга). Инференс берёт `weights/hf/lightonai/LightOnOCR-2-1B`. По умолчанию читает все картинки и PDF в `/workspace/images` и пишет текст в `/workspace/runs/lightonocr`. Файн-тюнинг берёт `weights/hf/lightonai/LightOnOCR-2-1B-base`. Ссылка на base: https://huggingface.co/lightonai/LightOnOCR-2-1B-base

**Файн-тюнинг:** LoRA/QLoRA. Требует 24GB+ VRAM для full-precision, ~8GB для 4-bit [citation:2][citation:8].

**Когда выбирать:**
- Документы, сканы, таблицы, чеки, формулы.
- Мультиязычные документы.
- Если нужен end-to-end (без пайплайна детектор+распознаватель).

**Docker:**
```bash
docker build -f lightonocr_docker -t lightonocr .

# Инференс
docker run -it --rm --gpus all --shm-size=8g \
    -v $(pwd)/images:/workspace/images \
    -v $(pwd)/runs:/workspace/runs \
    -v $(pwd)/logs:/workspace/logs \
    -v $(pwd)/../weights:/workspace/weights \
    lightonocr

# LoRA файн-тюнинг
docker run -it --rm --gpus all --shm-size=8g \
    -v $(pwd)/datasets:/workspace/datasets \
    -v $(pwd)/runs:/workspace/runs \
    -v $(pwd)/../weights:/workspace/weights \
    --entrypoint python lightonocr /workspace/finetune_lora.py --data /workspace/datasets
```

## PaddleOCR
Лицензия: Apache 2.0.

Что это: тулкит для традиционного OCR. Детектор текста (DB) + распознаватель (CRNN/SVTR).

Плюсы:

Мультиязычность (80+ языков).

ONNX/TensorRT экспорт.

Готовая экосистема.

Минусы:

Документация в основном на китайском.

Официальные Docker-образы:

paddleocr-vl:latest-nvidia-gpu (~13 GB) .

paddleocr-vl:latest-amd-gpu (~15 GB) .

Когда выбирать:

Промышленный OCR с готовыми пайплайнами.

Если нужен ONNX/TensorRT.

Docker:

```bash
docker build -f paddleocr_docker -t paddleocr .

docker run -it --rm --gpus all --shm-size=8g \
    -v $(pwd)/datasets:/workspace/datasets \
    -v $(pwd)/logs:/workspace/logs \
    -e TASK=det \
    paddleocr
```

## RapidOCR

**Лицензия:** Apache 2.0. Код RapidAI и ONNX-веса, снятые с PaddleOCR, тоже Apache 2.0.

**Что это:** детектор текста, классификатор угла и распознаватель. Считает через ONNX Runtime, поэтому образ легче PaddleOCR и не тянет веса при запуске. По умолчанию PP-OCRv6 small. Другие языки и размеры лежат рядом в `weights/rapidocr` и выбираются переменными `DET_MODEL`, `REC_MODEL`, `CLS_MODEL`.

```bash
cd my_recognizers
docker build -f rapidocr_docker -t rapidocr .
docker run --rm --gpus all \
  -v /path/to/images:/workspace/images \
  -v /path/to/runs:/workspace/runs \
  -v /path/to/my_containers/weights:/workspace/weights \
  rapidocr
```

Текст и рамки пишутся в `/workspace/runs/rapidocr/rapidocr.json`. Без GPU: `-e USE_CUDA=0`.

## PaddleOCR-VL

**Лицензия:** Apache 2.0. Код PaddleOCR 3.8 и веса `PaddlePaddle/PaddleOCR-VL-1.8`.

**Что это:** разбор страницы. Модель находит блоки, восстанавливает порядок чтения и пишет Markdown и JSON. Таблицы и формулы входят в тот же проход. Распознавание графиков и печатей включается отдельно: `USE_CHART_RECOGNITION=1`, `USE_SEAL_RECOGNITION=1`. По умолчанию `PIPELINE_VERSION=v1.8`. Версия `v1.6` тоже Apache 2.0.

Локальный снимок весов кладётся в `weights/hf/PaddlePaddle/PaddleOCR-VL-1.8`. Макет PP-DocLayout при первом запуске скачивается в `weights/paddle_home`.

```bash
cd my_recognizers
docker build -f paddleocr_vl_docker -t paddleocr-vl .
docker run --rm --gpus all --shm-size=8g \
  -v /path/to/images:/workspace/images \
  -v /path/to/runs:/workspace/runs \
  -v /path/to/weights:/workspace/weights \
  paddleocr-vl
```

## MMOCR
Лицензия: Apache 2.0.

Что это: модульный OCR-конструктор от OpenMMLab. Тот же принцип, что у MMDetection/MMSegmentation.

Ключевые компоненты:

Детекция текста: DBNet, PSENet, PANet.

Распознавание: CRNN, SAR, SEG, ABINet.

KIE (Key Information Extraction).

Метрики:

WordMetric — word-level accuracy (exact, ignore_case, ignore_case_symbol) .

OneMinusNEDMetric — 1-N.E.D (normalized edit distance) .

Пример из твоего workflow:

0_word_acc: 0.958, 0_1-N.E.D: 0.9787 — отличные результаты.

Когда выбирать:

Если ты уже в экосистеме OpenMMLab.

Если нужна модульность (backbone + neck + head).

Если нужны специфические распознаватели (SAR, SEG).

Docker:

```bash
docker build -f mmocr_docker -t mmocr .

docker run -it --rm --gpus all --shm-size=8g \
    -v $(pwd)/datasets:/workspace/datasets \
    -v $(pwd)/work_dirs:/workspace/work_dirs \
    -e CONFIG=configs/textrecog/crnn/crnn_nlmk_chvk_dataset.py \
    mmocr
```

## Какую модель выбирать
| Задача | Рекомендация |
| --- | --- |
| Страница в Markdown: абзацы, таблицы, формулы | PaddleOCR-VL-1.8 |
| Сплошной текст документа без разбора макета | LightOnOCR-2-1B |
| Промышленный OCR, своё обучение и экспорт | PaddleOCR |
| Тот же промышленный OCR на готовых ONNX | RapidOCR |
| Свой CRNN, SAR, модульный стек | MMOCR |
| Мелкий текст и отдельные строки | MMOCR CRNN, либо PaddleOCR / RapidOCR |

### Если подходят несколько
| Задача | Контейнеры | Чем отличаются |
| --- | --- | --- |
| Прочитать документ | PaddleOCR-VL, LightOnOCR, Florence-2, Qwen3-VL | PaddleOCR-VL сохраняет макет, таблицы и формулы в Markdown. LightOnOCR отдаёт текст страницы одной моделью. Florence-2 короче и умеет рамки областей. Qwen3-VL отвечает на вопрос по странице, готовый разбор макета не пишет. |
| Поток кадров с цеха или склада | PaddleOCR и RapidOCR | Один пайплайн: найти строку, выровнять угол, распознать. PaddleOCR учит свои данные и экспортирует. RapidOCR берёт уже лежащие ONNX из `weights/rapidocr` и стартует без Paddle. |
| Свой распознаватель | MMOCR и PaddleOCR | MMOCR собирает backbone и голову как MMDetection. PaddleOCR даёт готовые det+rec конфиги и мультиязычные словари. |
| Таблица | PaddleOCR-VL и Table Transformer | PaddleOCR-VL читает таблицу внутри страницы. Table Transformer отдельно размечает ряды и ячейки, если нужна структура сетки. |

## Лицензии
| Модель | Лицензия | Коммерческое использование |
| --- | --- | --- |
| LightOnOCR-2-1B | Apache 2.0 | ✅ Да |
| PaddleOCR | Apache 2.0 | ✅ Да |
| RapidOCR | Apache 2.0 | ✅ Да |
| PaddleOCR-VL-1.8 | Apache 2.0 | ✅ Да |
| MMOCR | Apache 2.0 | ✅ Да |

Все пять контейнеров можно использовать в закрытых коммерческих продуктах.
