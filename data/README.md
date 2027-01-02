# Данные WebUI

[Скачать обе версии набора, ZIP, 265 МиБ](https://github.com/XLasel/misis-article-webui/releases/download/v1.0/WebUI-data.zip) · [Манифесты](manifests/) · [Статья для МИСИС](../paper/draft_ru.md) · [Журнальная рукопись](../paper/journal/draft_ru.md)

Две версии одного набора для проверки результатов по девяти классам. Основная версия исследования — **v2.2**. Версия v2.1 нужна для сопоставления правил разметки. Все изображения v2.2 есть в v2.1, поэтому объёмы выборок нельзя суммировать.

| Версия | Обучение | Валидация | Тест | Всего JPEG | Рамки | Файлы по манифесту |
|---|---:|---:|---:|---:|---:|---:|
| v2.1 | 1 698 | 300 | 298 | 2 296 | 1 761 | 4 601 |
| v2.2 | 1 656 | 292 | 294 | 2 242 | 1 690 | 4 493 |

## Состав и проверка

Архив содержит снимки в формате JPEG, рамки в форматах YOLO и COCO, сведения о выборках и правилах разметки, списки исключений и описание источников. В версии 2.2 авторы уточнили границы 229 областей, удалили 71 рамку и исключили 27 пар, в которых после проверки не осталось целевых областей. Обе половины каждой пары остаются в одной выборке.

Скачайте архив в корень проекта и распакуйте в отдельную папку. Команды для Python 3.12 проверяют каждый файл по размеру и SHA-256, используя списки из репозитория.

```sh
python -m zipfile -e WebUI-data.zip build/webui
python scripts/verify_dataset.py --data build/webui/data/processed/webui-v2.1 --manifest data/manifests/webui-v2.1.files.csv
python scripts/verify_dataset.py --data build/webui/data/processed/webui-v2.2 --manifest data/manifests/webui-v2.2.files.csv
```

Контрольная сумма SHA-256 архива `WebUI-data.zip` равна `cf6c7f9f3758d29520c927aa1085d4de1a3f2591679169f89a5bfa2a1f6504ac`. Для использования с конфигурациями обучения скопируйте каталог `build/webui/data/processed` в `data/processed`.

Набор охватывает синтетические страницы. Внешние сайты представлены в репозитории результатами измерений. Снимки этих сайтов и индивидуальные ответы участников в архив не включены.

## Источники изображений и условия использования


В синтетические макеты встроены фотографии из scikit-image и scikit-learn. Генератор кадрировал и масштабировал их, к некоторым вариантам применял зеркальное отражение и цветокоррекцию. Сведения об отдельных фотографиях приведены по сохранённой проверке источников.

| Изображение | Авторство и источники |
|---|---|
| Фотография чашки кофе | Rachel Michetti, Pikolo Espresso Bar. [Документация coffee](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.coffee) указывает CC0. |
| Кошка Chelsea | Stefan van der Walt. [Документация chelsea](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.chelsea) указывает CC0. |
| Hubble eXtreme Deep Field | NASA, ESA, G. Illingworth, D. Magee, P. Oesch (University of California, Santa Cruz), R. Bouwens (Leiden University), HUDF09 Team. [Карточка NASA](https://science.nasa.gov/asset/hubble/hubble-extreme-deep-field-xdf/) |
| china.jpg | Daniel Büchele (danielbuechele), [IMG_2143](https://www.flickr.com/photos/danielbuechele/6061409035/), [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/). |
| Falcon 9 | Official SpaceX Photos, [DSCOVR](https://www.flickr.com/photos/spacex/16511594820/). При сверке в карточке указана [CC BY-NC 2.0](https://creativecommons.org/licenses/by-nc/2.0/), сведения в [документации rocket](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.rocket) отличаются. |
| flower.jpg | Vultilion, [A flower](https://www.flickr.com/photos/vultilion/6056698931/). При сверке в карточке указана [CC BY-SA 2.0](https://creativecommons.org/licenses/by-sa/2.0/), сведения в [описании scikit-learn](https://raw.githubusercontent.com/scikit-learn/scikit-learn/main/sklearn/datasets/images/README.txt) отличаются. |

К фотографиям применяются условия их правообладателей. Авторы не распространяют единую лицензию на все изображения набора.


## Демонстрационное подмножество Shift120

[249 изображений, разметка и программа проверки, ZIP](https://github.com/XLasel/misis-article-webui/releases/download/v1.7/Shift120-demo83.zip) · [Прогнозы на всех 120 сценариях](../results/shift-phase/cases.json)

Отобраны все 83 сценария, для которых в исходных синтетических страницах нет сторонних фотографий. Результаты алгоритмов при отборе не учитывались. Каждый сценарий содержит исходный кадр, версию со сдвигом и контрольную версию с изменением текста. Для просмотра откройте `index.html` из распакованного архива. Для запуска пяти методов на изображениях следуйте инструкции в архиве. Показатели этого подмножества отличаются от показателей статьи на всех 120 сценариях.

SHA-256 архива `Shift120-demo83.zip` — `9526a49b5ef49215c269b13e2c24ee3ad73da6d0be61ec9faf01df113672b17e`.
