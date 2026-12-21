# CV Classification & Anomaly Detection & Generation Pipeline
Шесть Docker-контейнеров для задач классификации, поиска аномалий и генерации изображений.

## Обзор
| # | Модель | Задача | Лицензия | Особенность |
| --- | --- | --- | --- | --- |
| 1 | timm | Классификация | Apache 2.0 | 800+ моделей, простой API |
| 2 | MMPretrain | Классификация | Apache 2.0 | Модульный конструктор |
| 3 | DINOv2 | Эмбеддинг и поиск похожего кадра | Apache 2.0 | Без текстовых меток, facebook/dinov2-base |
| 4 | Anomalib | Anomaly detection | Apache 2.0 | 15+ алгоритмов, PatchCore |
| 5 | PatchCore | Anomaly detection | Apache 2.0 | Standalone, WideResNet-50 |
| 6 | BigGAN | Class-conditional генерация | MIT | FID 36.94, ImageNet |

## timm
Лицензия: Apache 2.0.

Что это: библиотека с 800+ предобученными моделями для классификации. timm.create_model('resnet50', pretrained=True) — и модель готова [citation:13].

Docker:

```bash
docker build -f timm_docker -t timm-cls .
docker run -it --rm --gpus all --shm-size=8g \
    -v $(pwd)/datasets:/workspace/datasets \
    -v $(pwd)/runs:/workspace/runs \
    -e MODEL_NAME=resnet50 -e EPOCHS=20 \
    timm-cls
```
Когда выбирать: быстрый прототип, одна модель, гибкость.

## MMPretrain
Лицензия: Apache 2.0.

Что это: классификация от OpenMMLab. Fine-tuning через config inheritance: копируешь базовый конфиг, меняешь num_classes и frozen_stages.

Docker:

```bash
docker build -f mmpretrain_docker -t mmpretrain .
docker run ... -e CONFIG=configs/resnet/resnet50_8xb32_in1k.py mmpretrain
```
Когда выбирать: если ты уже в OpenMMLab, нужна модульность.

## DINOv2
Лицензия: Apache 2.0 на код и на веса `facebook/dinov2-base`. DINOv3 в коллекцию не входит.

Что это: визуальный энкодер. `MODE=embed` пишет L2-нормализованный вектор кадра. `MODE=search` сравнивает кадры из `INPUT` с кадрами из `QUERIES`.

```bash
docker build -f dinov2_docker -t dinov2 .
docker run --rm --gpus all --shm-size=8g \
  -v /path/to/images:/workspace/images \
  -v /path/to/queries:/workspace/queries \
  -v /path/to/runs:/workspace/runs \
  -v /path/to/weights:/workspace/weights \
  -e MODE=search \
  dinov2
```
Когда выбирать: нужен похожий кадр по внешнему виду, без текстовой метки. Если класс задаётся названием, бери SigLIP 2.

## Anomalib
Лицензия: Apache 2.0.

Что это: Intel-фреймворк для anomaly detection. Обучение только на нормальных данных, поиск дефектов без разметки.

Как готовятся данные. В обучение идут кадры, про которые известно, что на них нет дефекта. Рамки и классы `defect_1`, `defect_2` модели не нужны: она не учит виды брака. Если LabelMe всё же размечен, контейнер использует метки из `obj.names` только чтобы отделить дефектные кадры и положить их в тест. На проверке и на инференсе модель получает и нормальные, и дефектные кадры и отвечает, насколько кадр не похож на норму, а не какой это класс дефекта.

Ключевые цифры:

PatchCore: 0.980 AUROC на MVTec AD (image-level).

Robust к domain shift.

Docker:

```bash
docker build -f anomalib_docker -t anomalib .
docker run ... -e ANOMALIB_MODEL=Patchcore -e CATEGORY=default anomalib
```
Когда выбирать: промышленный контроль качества, дефекты редки, разметка сложна.

## PatchCore (standalone)
Лицензия: Apache 2.0.

Что это: чистая реализация PatchCore без Anomalib. Полезно для кастомизации. Данные те же, что у Anomalib: в память банка идут только нормальные кадры, дефектные нужны для проверки, классы `defect_1` и `defect_2` алгоритм не учит.

Алгоритм:

Pretrained CNN (WideResNet-50) извлекает mid-level features.

Memory bank из patch-level features.

Coreset subsampling для ускорения.

Anomaly score = max distance до nearest neighbour.

Docker:

```bash
docker build -f patchcore_docker -t patchcore .
docker run ... -v $(pwd)/datasets:/workspace/datasets patchcore
```
Когда выбирать: нужна кастомизация алгоритма.

## BigGAN
Лицензия: MIT.

Что это: class-conditional GAN 2018 года от DeepMind. Управляешь классом объекта через embedding — модель генерирует изображения заданного класса.

Ключевые цифры (ImageNet):

FID 36.94 (против 67.82 у DCGAN) — почти в 2 раза лучше.

IS 7.61 (против 4.87).

SSIM 0.856 (против 0.731).

PSNR 28.12 (против 22.15).

Варианты весов: ImageNet 128×128, 256×256, 512×512; CIFAR-10 32×32. Доступны через MMagic и HuggingFace.

Docker:

```bash
docker build -f biggan_docker -t biggan .

docker run -it --rm --gpus all --shm-size=8g \
    -v $(pwd)/runs:/workspace/runs \
    -v $(pwd)/logs:/workspace/logs \
    -e CLASS_ID=207 \
    -e NUM_IMAGES=4 \
    biggan
```
Когда выбирать:

Class-conditional генерация.

Эксперименты с GAN.

Baseline для сравнения с diffusion-моделями.

Аугментация данных (генерация дополнительных примеров класса).

⚠️ BigGAN vs DCGAN: BigGAN даёт значительно лучшее качество (FID 36.94 против 67.82), более разнообразные изображения и лучше работает на сложных классах. DCGAN стоит использовать только для обучения/экспериментов — для production бери BigGAN.

## Какую модель выбирать
| Задача | Рекомендация |
| --- | --- |
| Классификация: быстрый прототип | timm |
| Классификация: OpenMMLab | MMPretrain |
| Класс по названию, без папок с фото | `my_vlm/siglip2_docker` |
| Похожий кадр без текстовой метки | DINOv2 |
| Anomaly detection: production | Anomalib |
| Anomaly detection: кастомизация | PatchCore standalone |
| Class-conditional генерация | BigGAN |
| Аугментация данных через генерацию | BigGAN |

### Если подходят несколько
| Задача | Контейнеры | Чем отличаются |
| --- | --- | --- |
| Класс по размеченным папкам | timm и MMPretrain | timm быстрее собрать: одна переменная `MODEL_NAME` и сотни архитектур, на диске уже есть ResNet-50. MMPretrain нужен, когда классификатор должен жить в тех же конфигах, что и остальные модели OpenMMLab. |
| Класс без обучающих фото | SigLIP 2 | Сравнивает кадр с текстовой меткой. timm и MMPretrain без своих примеров класс не выучат. |
| Похожий кадр | SigLIP 2 и DINOv2 | SigLIP 2 умеет и текст, и поиск. DINOv2 ищет только по визуальному сходству. |
| Брак по нормальным кадрам | Anomalib и PatchCore | Anomalib — набор алгоритмов и готовый production-контур. Отдельный PatchCore берут, когда нужно править сам алгоритм на WideResNet-50. |
| Добавить картинки класса | BigGAN, FLUX.2, SDXL | BigGAN генерирует по номеру класса ImageNet. FLUX.2 и SDXL генерируют по тексту и лежат в папке генерации. |

## Лицензии
| Модель | Лицензия | Коммерческое использование |
| --- | --- | --- |
| timm | Apache 2.0 | ✅ Да |
| MMPretrain | Apache 2.0 | ✅ Да |
| DINOv2 | Apache 2.0 | ✅ Да |
| Anomalib | Apache 2.0 | ✅ Да |
| PatchCore | Apache 2.0 | ✅ Да |
| BigGAN | MIT | ✅ Да |
Все шесть — permissive (MIT или Apache 2.0). Коммерческое использование разрешено без раскрытия кода.
