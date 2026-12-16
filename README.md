# Flowers ML — итог команды

Классификация 30 видов цветов по вырезкам из букетов. **Все модели, допущенные к итоговому решению, начинали со случайных весов.** Для внутреннего обучения на полных букетах использовались только изображения из официального набора. Внешние веса, изображения и признаки запрещены правилами этапа.

## С чего начать проверку

1. [Итоговый блокнот](notebooks/final_team_ensemble.ipynb) ([открыть в Colab](https://colab.research.google.com/github/RunSergey/Flowers_ML/blob/final-2026-12-16/notebooks/final_team_ensemble.ipynb)) — простое объяснение, графики, проверка весов и создание `submission.csv`.
2. [Подробный отчёт](docs/FINAL_REPORT.md) — вся доступная история команды, роли, результаты и ограничения оценки.
3. [Лучший сабмит](results/final/submission_best.csv) — 676 строк в порядке `sample_submission.csv`. **Это локальный кандидат; Kaggle score пока неизвестен.**
4. [Все сравниваемые сабмиты](results/final/) — отдельно исходная пара, пара с Антоном, пара с Викой и ансамбль всей команды; [точные метрики и хеши](results/final/ensemble_report.json).
5. **Веса лучшего решения:** [ResNet‑50](https://github.com/RunSergey/Flowers_ML/releases/download/final-2026-12-16/resnet50_240_pu_fold0.pt) и [ResNet‑18](https://github.com/RunSergey/Flowers_ML/releases/download/final-2026-12-16/resnet18_pu_fold0.pt) в [GitHub Release](https://github.com/RunSergey/Flowers_ML/releases/tag/final-2026-12-16). Их SHA‑256 указаны ниже и проверяются в итоговом блокноте.

| Модель | Fold 0 Balanced Accuracy | Роль |
|---|---:|---|
| ResNet‑50, 240 px, собственное PU‑обучение на букетах | 0,65091 | основная |
| ResNet‑18, 160 px, собственное PU‑обучение на букетах | 0,63134 | вторая модель |
| **Среднее двух вероятностей** | **0,66991** | **лучший сабмит** |
| Добавить модель Антона | 0,67043 | прирост слишком мал: +0,00052 BA |
| Добавить модель Вики, переобученную с нуля | 0,65488 | хуже пары |
| Все четыре модели | 0,65011 | хуже пары |

Пары и полный ансамбль проверены на одном отложенном fold 0: 1144 кропов из 439 букетов. Fold 0 уже использовался при выборе моделей, поэтому оценка рабочая и может быть оптимистичной. Для решения о добавлении участника зафиксирован порог **+0,01 BA**; ни один дополнительный состав его не достиг. Метрика скрытого теста неизвестна.

## Блокноты и код

| Участник | Работа | Статус |
|---|---|---|
| Сергей | [ResNet‑50: полные букеты → кропы](notebooks/sergey/resnet50_240_pu_colab.ipynb) ([Colab](https://colab.research.google.com/github/RunSergey/Flowers_ML/blob/final-2026-12-16/notebooks/sergey/resnet50_240_pu_colab.ipynb)), [ResNet‑18 PU](notebooks/sergey/bouquet_pu_pretraining.ipynb) ([Colab](https://colab.research.google.com/github/RunSergey/Flowers_ML/blob/final-2026-12-16/notebooks/sergey/bouquet_pu_pretraining.ipynb)) | допустимые, входят в итог |
| Антон | [исходный Colab](notebooks/anton/original_scratch_resnet50.ipynb), [локальный runner](src/resnet50_scratch.py) | `weights=None`, проверен на том же fold |
| Вика | [архивный классификатор](notebooks/vika/original_pretrained_resnet18_UNSAFE.ipynb), [архивный детектор](notebooks/vika/original_detector_incomplete.ipynb), [исправленный runner](src/team_vika_scratch.py) | архивный классификатор использует запрещённые веса; в сравнение включён только наш новый запуск с `weights=None` |

Точный код исходного запуска ResNet‑18 сохранён в [`src/reproduce_ai/`](src/reproduce_ai/). [`src/final_inference.py`](src/final_inference.py) пересчитывает предсказания по двум итоговым checkpoint; [`src/build_team_ensemble.py`](src/build_team_ensemble.py) проверяет ID, вероятности, метрики и пишет CSV.

## Как пересчитать локально

Положить официальный датасет в `data/raw/` и веса в `weights/final/`, затем установить PyTorch, Torchvision, NumPy и Pillow. Готовые вероятности в `results/final/probabilities/` позволяют быстро проверить именно усреднение:

```bash
python src/final_inference.py --verify
python src/build_team_ensemble.py
```

`--verify` сравнивает предсказанные классы с сохранёнными массивами; на имеющейся GPU все метки совпали. Для нового экспорта без проверки уберите `--verify`.

SHA‑256 основных весов:

```text
resnet50_240_pu_fold0.pt  76795cdaa442af9e1b283d2c66c07ff20bcb00f9a8789aa73b9a6ccb0e4f090e
resnet18_pu_fold0.pt      b44783dbe23f12a1ea0ec40cdea2bba3859d4375fb1fb56960c31f05a6918036
submission_best.csv       89209717f4772e5ffd0c036269a25db3e0c1ac4c7d95d9f19a11b65001cb6c15
```

Датасет не размещаем в репозитории: он выдаётся участникам [на странице соревнования](https://www.kaggle.com/competitions/bouquet-flowers-yndxlcm). Историю экспериментов и известные ограничения см. в [отчёте](docs/FINAL_REPORT.md).
