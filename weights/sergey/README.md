# Веса Сергея

Оба файла — законченные классификаторы из запуска 17 декабря. Они стартовали с `weights=None`, прошли PU-обучение на официальных букетах и затем обучение на кропах folds 1–2 с ручной разметкой и grayscale-аугментацией. Fold 0 использовался для выбора лучшей эпохи.

- `resnet18_manual_pu_fold0.pt`: вход 160×160, epoch 132, BA fold 0 = 0,67732.
- `resnet50_manual_pu_fold0.pt`: вход 240×240, epoch 134, BA fold 0 = 0,69379.

Внутри checkpoint находятся `model`, `backbone`, `size`, `epoch`, `fold`, `seed`, `weights=None`, `use_manual` и `grayscale_p`. Точные SHA-256 указаны в [манифесте](../manifest.json). Незавершённое обучение на всех фолдах сюда не включено.
