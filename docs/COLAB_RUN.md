# Запуск итогового блокнота в Google Colab

1. Откройте [итоговый блокнот](https://colab.research.google.com/github/RunSergey/Flowers_ML/blob/feature/sergey-model/notebooks/final_team_submission.ipynb).
2. В меню **Среда выполнения → Сменить среду выполнения** выберите GPU.
3. В секции **Секреты** добавьте свой `KAGGLE_API_TOKEN` и разрешите блокноту его читать. Поддерживаются JSON с `username`/`key` и новый строковый токен. Примите правила [соревнования Kaggle](https://www.kaggle.com/competitions/bouquet-flowers-yndxlcm) под своим аккаунтом.
4. Выберите **Выполнить все**. Блокнот клонирует ветку, скачает официальный датасет, проверит SHA-256 четырёх весов и создаст два CSV.
5. `submission.csv` — основной проверенный вариант из двух новых моделей Сергея; `results/final/submission_team_latest.csv` — ансамбль всех четырёх участников.

Для проверки обучения отдельно откройте блокноты в папках участников. Ручная разметка уже находится в репозитории в `data/manual/human_annotations_v32.jsonl`. Секреты и исходный датасет в GitHub не хранятся.
