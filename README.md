# Flowers ML — итоговый проект команды

Классифицируем 30 видов цветов по вырезкам из фотографий букетов. В итоговом блокноте собраны четыре модели: две Сергея, одна Антона и одна Вики. Основной проверенный submission использует пару моделей Сергея; отдельный командный кандидат использует все четыре. Все модели созданы со случайных весов. Датасет берётся только из [соревнования Kaggle](https://www.kaggle.com/competitions/bouquet-flowers-yndxlcm); ручная разметка сделана по фотографиям этого же набора.

**[Итоговый Google Документ для проверки](https://docs.google.com/document/d/1rnQK6ui1PmXCWzk9Hk1cOpE614xjiM3SuOk4KJUliPQ/edit?usp=drivesdk)** — краткая история работы, роли участников, финальный рецепт, графики и все основные ссылки.

## С чего начать

1. [Итоговый блокнот](notebooks/final_team_submission.ipynb) — загружает готовые веса и создаёт `submission.csv`. [Открыть в Colab](https://colab.research.google.com/github/RunSergey/Flowers_ML/blob/feature/sergey-model/notebooks/final_team_submission.ipynb).
2. [Основной submission](submission.csv) — пара новых моделей Сергея, 676 строк в порядке `sample_submission.csv`. [Командный кандидат из четырёх моделей](results/final/submission_team_latest.csv) сохранён отдельно.
3. [Манифест весов](weights/manifest.json) — пути, SHA-256, происхождение и назначение каждого чекпоинта. Файлы лежат в `weights/sergey/`, `weights/anton/`, `weights/vika/`.
4. [Полный отчёт](docs/FINAL_REPORT.md) — ход работы, роли, предобработка, результаты, графики и ограничения.

Для запуска в Colab нужен свой секрет `KAGGLE_API_TOKEN` и принятые правила конкурса. Блокнот сам клонирует эту ветку, скачивает данные Kaggle, проверяет контрольные суммы весов и сохраняет CSV. Локально достаточно положить официальный набор в `data/raw/` и выполнить блокнот из папки проекта. Секреты и исходные изображения в GitHub не загружаются.

Сообщённый командой [результат Kaggle 0,61423](https://www.kaggle.com/competitions/bouquet-flowers-yndxlcm/submissions#) относится к уже отправленной версии. Для двух новых CSV в этой ветке Kaggle score пока не зафиксирован; не приписывайте им этот результат.

## Открыть решения в Colab

- [Итоговый ансамбль и готовые CSV](https://colab.research.google.com/github/RunSergey/Flowers_ML/blob/feature/sergey-model/notebooks/final_team_submission.ipynb) — воспроизводимый инференс из сохранённых весов.
- Сергей: [новая ResNet-18](https://colab.research.google.com/github/RunSergey/Flowers_ML/blob/feature/sergey-model/notebooks/sergey/resnet18_manual_gray_pu_fold0.ipynb), [новая ResNet-50](https://colab.research.google.com/github/RunSergey/Flowers_ML/blob/feature/sergey-model/notebooks/sergey/resnet50_manual_gray_pu_fold0.ipynb), [ранняя ResNet-18 PU](https://colab.research.google.com/github/RunSergey/Flowers_ML/blob/feature/sergey-model/notebooks/sergey/bouquet_pu_pretraining.ipynb), [ранняя ResNet-50 PU](https://colab.research.google.com/github/RunSergey/Flowers_ML/blob/feature/sergey-model/notebooks/sergey/resnet50_240_pu_colab.ipynb).
- Антон: [последняя ResNet-18 с MixUp/CutMix](https://colab.research.google.com/github/RunSergey/Flowers_ML/blob/feature/sergey-model/notebooks/anton/notebook.ipynb), [ранняя ResNet-50](https://colab.research.google.com/github/RunSergey/Flowers_ML/blob/feature/sergey-model/notebooks/anton/original_scratch_resnet50.ipynb).
- Вика: [итоговая ResNet-18 с MixUp](https://colab.research.google.com/github/RunSergey/Flowers_ML/blob/feature/sergey-model/notebooks/vika/thebestmodel.ipynb), [сравнение RGB и grayscale](https://colab.research.google.com/github/RunSergey/Flowers_ML/blob/feature/sergey-model/notebooks/vika/ver2_0.ipynb), [EfficientNet-B0 с нуля](https://colab.research.google.com/github/RunSergey/Flowers_ML/blob/feature/sergey-model/notebooks/vika/last_model.ipynb). Остальные исходные опыты описаны в [папке Вики](notebooks/vika/README.md).

Все ссылки открывают блокноты прямо в Colab. Исходные опыты участников сохранены как исторические материалы: некоторые содержат локальные пути автора. Для проверки итогового submission запускайте первый блокнот.

## Итоговые модели

| Участник | Модель | Обучение и проверка | Сохранённый результат |
|---|---|---|---:|
| Сергей | ResNet-18, PU на букетах, ручная разметка, grayscale | train folds 1–2, validation fold 0 | BA **0,67732** |
| Сергей | ResNet-50, тот же подход | train folds 1–2, validation fold 0 | BA **0,69379** |
| Антон | ResNet-18, дополнительные кропы, MixUp/CutMix | train folds 1–2, validation fold 0 | BA **0,61269** при нашей проверке веса |
| Вика | ResNet-18, Dropout и MixUp | train folds 0–1, validation fold 2 | Accuracy **0,57043** в checkpoint |

Пара новых моделей Сергея дала **0,71209 Balanced Accuracy** в сохранённом запуске и **0,71348** при независимом пересчёте на fold 0. Добавление доступного веса Антона в [пересчёте](results/final/latest_fold0_evaluation.json) снизило BA до **0,70417**. Вика обучалась с использованием fold 0, поэтому общий ансамбль из четырёх моделей нельзя честно оценить на нём. `submission.csv` — лучший из сравнимых локальных вариантов; Kaggle score обоих CSV пока неизвестен.

## Блокноты участников

- [Сергей](notebooks/sergey/README.md): отдельно старые PU-эксперименты ResNet-18/50, отдельно новые ResNet-18/50 с ручной разметкой и grayscale, а также сохранённый остановленный запуск.
- [Антон](notebooks/anton/README.md): его README и [последний блокнот](notebooks/anton/notebook.ipynb) перенесены из ветки `feature/anton-model` без изменения. [Пояснение по весам](notebooks/anton/INTEGRATION.md) фиксирует расхождение заявленного и воспроизведённого качества.
- [Вика](notebooks/vika/README.md): все восемь блокнотов из ветки `future/Vika-model`, результаты цветовых экспериментов и MixUp. Ветка содержала также опыты с предобученной ResNet; они описаны, но не используются для сдачи.

## Где лежат результаты

- [Истории и графики новых моделей Сергея](results/sergey/manual_pu_fold0/)
- [Проверка веса Антона](results/anton/latest_resnet18_validation.json)
- [Состав и контрольная сумма командного submission](results/final/submission_team_latest.json)
- [Ручная разметка](data/manual/human_annotations_v32.jsonl) и [её описание](data/manual/README.md)
- [Flowers Lab](active_learning/README.md) — исходный код программы ручной разметки, проверенные входные предложения и scratch-вес для внутренних обновлений. Рабочая SQLite-база и кэши не нужны для проверки итогового датасета.
- [Предыдущий отчёт от 16 декабря](docs/REPORT_2026-12-16.md), [его итоговый блокнот](notebooks/archive_team_ensemble_2026-12-16.ipynb) и [архивные кандидаты submission](results/final/)

В `weights/vika/` сохранены семь чекпоинтов экспериментов со случайной инициализацией; в итоговом блокноте используется лучший доступный MixUp-чекпоинт. Два файла из ветки Вики не включены: `best_flower_resnet18.pth` связан с `ResNet18_Weights.DEFAULT`, а `best_bouquet_model.pth` имеет неоднозначное происхождение из двух блокнотов, один из которых использует `weights="DEFAULT"`.
