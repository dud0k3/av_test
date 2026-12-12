# Ранжирование объявлений в поиске

NDCG@10 на Stepik — **0,33043994**.

Для каждой пары `search_id, item_id` считаю скор. Начальный скор беру из `pctr`, затем уточняю его двумя моделями LightGBM и двумя XGBoost. Использую цену, историю просмотров, совпадение запроса с заголовком и сравнения с другими показами объявления. Модели учатся сравнивать объявления внутри одной выдачи.

Признаки с метками считаются по прошлым дням. Для сравнения показов используются атрибуты из всего выданного набора, включая другие запросы в тесте.

## Запуск

Нужен Python 3.12. Положите в папку `data/` файлы организаторов: `train.csv.gz`, `test.csv.gz`, `sample_submission.csv` и `pack_submission.py`.

Из корня репозитория:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python train.py --data data --out result
```

На macOS для LightGBM может понадобиться `brew install libomp`. При первом запуске скачивается модель `intfloat/multilingual-e5-small` (около 470 МБ). Для полного прогона желательно 16 ГБ оперативной памяти и 10 ГБ на диске. Чтобы посчитать метрику по дням 2–4, добавьте `--validate`.

`result/submission.csv` содержит прогнозы, `result/submission-top10.txt` — готовый ответ для Stepik. Веса и параметры сохраняются в `result/`.

Повторный прогноз по сохранённым весам:

```bash
python predict.py --data data --model-dir result --out restored
```
