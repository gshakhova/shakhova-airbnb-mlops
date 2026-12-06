# ДЗ1. ML-пайплайн и Docker

## Окружение conda - mlops26:

```bash
conda create -n mlops26 python=3.11 -y
conda activate mlops26
conda install jupyterlab ipykernel pandas boto3 -y
python -m ipykernel install --user --name mlops26
```

## Источник данных:

S3, данные лежат в Яндекс бакете `mlops26-course-bucket` с ключом `prepared/listings.csv`, регион `ru-central1`.
 
Локальный запасной файл - `data/listings.csv` (копия того же снимка данных, не добавляется в Git). 
	
## Запуск Jupyter с ядром Python (mlops26):
	
```bash
conda activate mlops26
jupyter lab
```

Открываем `01_read_data.ipynb` и выбираем ядро Python (mlops26).

## Обучение и оценка модели, файл `01_training.ipynb`

* Данные и очистка: используется датасет `listings.csv` (London Airbnb, снимки `2026-03-21`, `2026-06-19`, `2026-09-17`), удалены полные дубликаты по всем столбцам - всего 960 полных дубликатов.
* Признаки: географические (`latitude`, `longitude`, расстояние до Charing Cross по формуле Haversine), календарные (`snapshot_month`, `snapshot_quarter`, выделенные из `snapshot_date`), характеристики размещения и флаги пропусков (`*_isna`). Идентификатор `listing_id` не используется как числовой признак и сохраняется для контроля разбиения.
* Разделение без утечки данных: сплит по дате снимка (`2026-03-21` — `train` (5 724 строки), `2026-06-19` — `validation` (6 846 строк), `2026-09-17` — `test` (6 621 строка) с проверкой непересечения выборок. Все шаги предобработки (`SimpleImputer`, `StandardScaler`, `OneHotEncoder`) встроены в `Pipeline` и `ColumnTransformer` и обучаются только на `train`.
* Модели и целевая переменная: сравнили `DummyRegressor(strategy='median')`, `Ridge`, `DecisionTreeRegressor` и `RandomForestRegressor` на исходной `price`, а также проверили гипотезу с `np.log1p(price)` через обертку `Log1pTargetRegressor` (с возвратом предсказаний в исходную шкалу через `np.expm1` и `np.clip`).
* Метрики и выбор модели: оценивали качество по `RMSE`, `MAE`, `MdAE`, `MAPE`, `MdAPE` и `R²`. Лучшей на `validation` оказалась модель `decis_tree_log1p` (RMSE = 288.82, MdAPE = 0.243, R² = 0.595), после чего она была однократно проверена на `test` (R² = 0.54).

## Воспроизводимый пайплайн, файл `02_pipeline.ipynb`

* Единый Pipeline: объединили генерацию признаков (`FunctionTransformer` с `features_processing` и `calc_haversine_km`), предобработку признаков (`ColumnTransformer` с числовой веткой `SimpleImputer(strategy=‘median’)` + `StandardScaler` и категориальной веткой `SimpleImputer(strategy="constant", fill_value="missing")` + `OneHotEncoder(handle_unknown="ignore", sparse_output=False)`) и модель `Log1pTargetRegressor(DecisionTreeRegressor(max_depth=7, random_state=RANDOM_STATE))`.
* Отсутствие утечек данных: все обучаемые преобразования и модель подгоняются исключительно на тренировочной выборке (2026-03-21), а валидация (2026-06-19) и тест (2026-09-17) проходят через готовый пайплайн без утечек.
* Сохранение и загрузка артефакта: обученный `Pipeline` сохранен в `model.pkl` через `pickle.dump` и проверен через `pickle.load` с получением предсказаний без повторного обучения.

## Batch Training with Docker 

Batch-обучение модели вынесено в `train.py` и запускается через Docker Compose (`Dockerfile` + `compose.yaml`).

## Создание `.env`

Создали локальный файл `.env` (добавлен в `.gitignore` и не коммитится) с параметрами и ключами доступа к Object Storage: 

```env 
AWS_ACCESS_KEY_ID=my_key_id 
AWS_SECRET_ACCESS_KEY=my_secret_key 
KEY_ID=my_key_id 
ACCESS_KEY=my_secret_key 
S3_BUCKET=mlops26-course-bucket 
S3_KEY=prepared/listings.csv 
S3_ENDPOINT_URL=[https://storage.yandexcloud.net](https://storage.yandexcloud.net) S3_REGION=ru-central1
```
