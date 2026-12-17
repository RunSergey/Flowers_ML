# Эксперименты Вики

В ветке `future/Vika-model` на 17 декабря лежали восемь содержательных блокнотов, но отдельного README в папке Вики не было. Ниже — карта их содержания. Исходные имена и код сохранены.

| Блокнот | Что делали | Статус для сдачи |
|---|---|---|
| [Experiments_flower.ipynb](Experiments_flower.ipynb) | ранняя ResNet-18 с `ResNet18_Weights.DEFAULT` | только история: предобученные веса запрещены |
| [Experiments_flower1.ipynb](Experiments_flower1.ipynb) | продолжение ранней ResNet-18, также `DEFAULT` | только история |
| [Ex_bouq.ipynb](Ex_bouq.ipynb) | модель для полных букетов с `weights=None` | эксперимент |
| [Ex_bouq1.ipynb](Ex_bouq1.ipynb) | модель букетов с `weights="DEFAULT"` | только история |
| [ex2.ipynb](ex2.ipynb) | простой ResNet-18 с нуля | эксперимент |
| [ver2_0.ipynb](ver2_0.ipynb) | RGB, сниженная насыщенность, grayscale 3ch и 1ch | четыре веса экспериментов |
| [last_model.ipynb](last_model.ipynb) | EfficientNet-B0 с `weights=None` | эксперимент, Accuracy в checkpoint 0,23010 |
| [thebestmodel.ipynb](thebestmodel.ipynb) | ResNet-18 с нуля → дообучение → MixUp; также другие пробы | **MixUp-вес включён в командный ансамбль** |

Лучший доступный итоговый чекпоинт `best_model_mixup.pth`: ResNet-18 с Dropout(0.4), размер 224 px, MixUp α=0.2, train folds 0–1, validation fold 2. Внутри checkpoint указаны эпоха 137 и Accuracy 0,57043. Код создаёт модель через `weights=None`. Проверка fold 2 и метрика Accuracy не сопоставимы напрямую с Balanced Accuracy Сергея и Антона на fold 0.

В `weights/vika/` сохранены семь файлов, относящихся к экспериментам со случайной инициализацией. `best_flower_resnet18.pth` не перенесён, потому что исходный эксперимент использовал предобученную ResNet-18. `best_bouquet_model.pth` не перенесён: два блокнота сохраняли файл под одинаковым именем, один с `weights=None`, второй с `weights="DEFAULT"`, и происхождение конкретного файла не доказано. `best_resnet18_scratch.pth` сохранён как эксперимент, но его `conv1.weight` имеет размер 3×3, тогда как опубликованный код создаёт стандартную ResNet-18 с 7×7; этот вес не участвует в инференсе.

Оригинальные пути `D:\\Isl` оставлены в блокнотах как часть истории экспериментов. Общий блокнот для сдачи использует переносимые пути репозитория.
