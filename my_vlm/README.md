# VLM: вопрос по кадру и поиск похожего

Три контейнера. И код, и веса разрешают коммерческую разработку без раскрытия своего кода.

| Файл | Модель | Лицензия | Когда |
|---|---|---|---|
| `florence2_docker` | Florence-2 base / large | MIT | Подпись, OCR с областями, детекция и grounding одним служебным промптом. |
| `qwen3vl_docker` | Qwen3-VL 2B / 8B Instruct | Apache 2.0 | Свободный вопрос по кадру: описание, счёт, взаимное положение, чтение текста. |
| `siglip2_docker` | SigLIP 2 base / large | Apache 2.0 | Класс по названию без обучающей выборки и поиск похожего кадра. |

Крупные варианты уже лежат на диске. Florence-2-large: `MODEL_ID=microsoft/Florence-2-large`. SigLIP 2 large: `MODEL_ID=google/siglip2-large-patch16-256`. Qwen3-VL 8B: `MODEL_ID=Qwen/Qwen3-VL-8B-Instruct`.

## Florence-2

Один чекпоинт закрывает несколько задач. `TASK`: `caption`, `detailed_caption`, `ocr`, `ocr_with_region`, `od`, `grounding`. Для grounding задай `TEXT`. По умолчанию `microsoft/Florence-2-base`.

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

## Qwen3-VL

Отвечает связным текстом на вопрос из `PROMPT`. Рамки в COCO-формате этот контейнер не пишет: для рамок по фразе бери Florence-2 или MM-Grounding-DINO. По умолчанию 2B, около 4.3 ГБ весов. 8B точнее на длинном рассуждении и мелком тексте, веса около 17.5 ГБ.

```bash
cd my_vlm
docker build -f qwen3vl_docker -t qwen3vl .
docker run --rm --gpus all --shm-size=8g \
  -v /path/to/images:/workspace/images \
  -v /path/to/runs:/workspace/runs \
  -v /path/to/weights:/workspace/weights \
  -e PROMPT="Сколько людей на кадре и что они держат?" \
  qwen3vl
```

Ответ пишется в `/workspace/runs/qwen3vl/qwen3vl.json`.

## SigLIP 2

`MODE=zeroshot` и `LABELS="ok,defect"` выбирают название без обучающих картинок. `MODE=embed` пишет вектор кадра. `MODE=search` сравнивает `INPUT` с `QUERIES`. По умолчанию `google/siglip2-base-patch16-224`. Large patch16-256 тяжелее и обычно стабильнее на мелких отличиях.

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

## Какую модель выбирать

| Задача | Что брать | Чем отличаются, если подходят обе |
|---|---|---|
| Короткая подпись или OCR с рамками областей | Florence-2 | Служебный токен задачи, на выходе разобранные поля. Base легче, large точнее на плотном тексте. |
| Вопрос своими словами, счёт, «что слева от станка» | Qwen3-VL | Свободный ответ. 2B для одной карты с запасом памяти, 8B когда важнее качество ответа. |
| Подпись и одновременно нужен связный разбор сцены | Florence-2 и Qwen3-VL | Florence-2 отдаёт структуру задачи. Qwen3-VL лучше держит длинный вопрос и несколько условий в одном промпте. |
| Класс по списку названий, без своих фото для обучения | SigLIP 2 | Считает сходство кадра с текстом метки. Ответа прозой не пишет. |
| Найти похожий кадр в галерее | SigLIP 2, `MODE=search` | Сравнивает эмбеддинги. Florence-2 и Qwen3-VL для поиска по галерее не предназначены. |
| Объект по фразе с рамкой | Florence-2 `TASK=grounding` | Qwen3-VL может назвать объект текстом, рамку в файл не кладёт. Для рамки в детекторе есть MM-Grounding-DINO. |
