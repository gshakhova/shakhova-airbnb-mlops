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
S3_ENDPOINT_URL=[https://storage.yandexcloud.net](https://storage.yandexcloud.net) 
S3_REGION=ru-central1
```

## Docker API и Docker Compose

Описали полный порядок запуска в Compose. 

`train` читает данные из S3, обучает Pipeline, сохраняет `model.pkl` в общий том и завершает работу. `api` ждёт успешного завершения `train`, затем загружает готовый Pipeline из того же тома и отвечает на HTTP-запросы. 

`train` - Dockerfile - batch-обучение: `python train.py`, завершается с кодом 0
`api` - Dockerfile.api - FastAPI-сервер: `uvicorn app:app`, работает постоянно

Из корня репозитория:

```bash
docker compose up --build
```

Во втором терминале проверим статус и логи:

```bash
docker compose ps -a
docker compose logs train
```

`train` -`Exited (0)`, а `api` - `Up (healthy)`.
В логах `train` выводятся метрики, и строка `Модель сохранена в /app/artifacts/model.pkl`.

Проверка:

```bash
curl http://localhost:8000/health
curl http://localhost:8000/model
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  --data-binary @request.json
```

Тело запроса `request.json` — первая строка датасета:

```json
{"latitude": 51.5111,
 "longitude": -0.19825,
 "accommodates": 2,
 "bathrooms": 1.0,
 "bedrooms": 1.0,
 "beds": 1.0,
 "minimum_nights": 4,
 "snapshot_date": "2026-09-17",
 " neighbourhood_cleansed": "Kensington and Chelsea",
 "property_type": "Entire rental unit",
 "room_type": "Entire home/apt"}
```

Ответ `/health`: `{"status":"ok","model_loaded":true}`.
Ответ `/predict`: `{"price":155.25,"model_version":"airbnb-price-dt-log1p-v1"}` — предсказанная цена.

Документация Swagger: http://localhost:8000/docs.

- У сервисов разные Dockerfile: в образ `train` попадают `boto3` и `train.py`, в образ `api` — `fastapi`, `uvicorn` и `app.py`. Общий код обоих — `airbnb_common.py`.
- `features_processing` и `Log1pTargetRegressor` вынесены в `airbnb_common.py`. Если оставить их в `train.py`, pickle сохранит ссылку `__main__.features_processing`, и API не сможет загрузить модель.
- Версия `scikit-learn` закреплена одинаковой в `requirements.txt` и `requirements-api.txt`, иначе pickle может не загрузиться.
- `model_artifacts` подключён обоим сервисам как `/app/artifacts`: `train` пишет, `api` только читает (`:ro`).
- `service_completed_successfully` означает: дождаться именно успешного завершения процесса обучения, а не просто появления контейнера. Если обучение упадёт, API не запустится.
- Модель загружается один раз при старте API (`lifespan`), без обучения.
- Контейнеры не отправляют pickle друг другу по HTTP. Они пользуются общим хранилищем.
- Ключи S3 не попадают ни в образ, ни в `compose.yaml`: они передаются из `.env` через переменные окружения.

*Повторное обучение*

Останавливаем систему и запускаем ее заново:

```bash
docker compose down
docker compose up --build
```

*Остановка*

`Ctrl+C` в терминале с `docker compose up`:

```bash
docker compose down
```

```bash
docker compose down --volumes
```

# ДЗ2. MLflow, тесты, CI и Streamlit

## MLflow: регистрация экспериментов - файл 03_mlflow.ipynb.

MLflow используется как Python-библиотека прямо в ноутбуке. 
Запуски записываются локально, метаданные в SQLite-базу mlflow.db, а файлы моделей в папку mlruns/ .

### Установка

```bash
conda activate mlops26
pip install -r requirements-mlflow.txt   # requirements.txt + mlflow==3.18.2
```

### Что сделано

- Из train.py вынесены функции build_pipeline(max_depth, min_samples_leaf), split_by_snapshot() и load_splits();
- Каждый запуск (mlflow.start_run) обучает полный Pipeline (FunctionTransformer(features_processing) -> ColumnTransformer -> Log1pTargetRegressor(DecisionTreeRegressor)) только на train (снимок 2026-03-21);
- Гиперпараметры (mlflow.log_params) - max_depth, min_samples_leaf, random_state, тип модели и преобразование таргета, источник данных и даты разбиения;
- Метрики (mlflow.log_metrics) - RMSE, MAE, MdAE, MAPE, MdAPE, R2 на validation (val_*) и на test (test_*);
- Артефакт - обученный Pipeline сохраняется через mlflow.sklearn.log_model с сигнатурой, примером входа и airbnb_common.py (code_paths). MLflow сохраняет sklearn в формате skops, поэтому собственные типы перечислены в skops_trusted_types. В конце ноутбука лучшая модель загружается обратно из MLflow и метрики на test пересчитываются; 
- 4 запуска - dt-depth5, dt-depth7-baseline (основная модель), dt-depth10, dt-depth10-leaf20. Таблица сравнения строится через mlflow.search_runs().

### Просмотр в UI

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
# http://127.0.0.1:5000
```

## Тесты

Тесты лежат в `tests/` и запускаются без S3, полного обучения и Docker -
маленькие синтетические данные, MagicMock вместо boto3-клиента, модель во временной папке.

```bash
python -m pip install -r requirements-dev.txt
pytest
```

- `tests/conftest.py` - фикстуры: синтетический набор, маленький обученный Pipeline, model.pkl в tmp_path;
- `tests/test_data.py` - чтение из S3 (mock) и fallback на локальный CSV, очистка и разбиение по snapshot_date, features_processing, to_frame;
- `tests/test_pipeline.py` - преобразования без NaN, one-hot с неизвестной категорией;
- `tests/test_save_load.py` - pickle, загрузка, те же предсказания;
- `tests/test_api.py` - POST/predict через FastAPI TestClient.

Результат: **26 passed**.

Подробности по фикстурам - `tests/conftest.py`:

- raw_listings - 61 синтетическая строка в формате prepared/listings.csv, пропуски в bathrooms/bedrooms, 1 дубликат и 1 NaN в price, лишний столбец id;
- train_data - признаки raw_feature_columns и цена без NaN и дублей;
- trained_pipeline - настоящий build_pipeline (max_depth=3) из train.py, обученный на 59 строках;
- model_file - model.pkl этого Pipeline во временной папке tmp_path;
- listing_json - корректное тело запроса;
- tmp_path, monkeypatch - встроены в pytest.

## CI - GitHub Actions, файл `.github/workflows/tests.yml`

Workflow сделан по шаблону из лекции "CD и GitHub Actions".

Workflow Tests запускается автоматически при каждом push (в любую ветку) и pull_request:

- `actions/checkout` скачивает код репозитория;
- `actions/setup-python` ставит Python 3.11 (как в Dockerfile), с кэшем pip;
- ставим зависимости - `pip install -r requirements-dev.txt`;
- запускаются тесты - `python -m pytest -v`.

Тесты используют маленькие синтетические данные, S3 подменяется mock-объектом,
API проверяется через FastAPI TestClient.

Результаты запусков находятся во вкладке Actions репозитория.

Локальная проверка:

```bash
pip install -r requirements-dev.txt
python -m pytest -v
```
