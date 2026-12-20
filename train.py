import os
import pickle
from pathlib import Path

import boto3
import numpy as np
import pandas as pd
from botocore.exceptions import BotoCoreError, ClientError

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer

from sklearn.metrics import (mean_absolute_error,
                             mean_absolute_percentage_error,
                             median_absolute_error,
                             r2_score,
                             root_mean_squared_error)

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from sklearn.tree import DecisionTreeRegressor

from airbnb_common import (MODEL_PATH,
                           RANDOM_STATE,
                           Log1pTargetRegressor,
                           category_columns,
                           features_processing,
                           numeric_columns,
                           raw_feature_columns)

S3_BUCKET = os.getenv("S3_BUCKET", "mlops26-course-bucket")
S3_KEY = os.getenv("S3_KEY", "prepared/listings.csv")
S3_ENDPOINT_URL = os.getenv("S3_ENDPOINT_URL", "https://storage.yandexcloud.net")
S3_REGION = os.getenv("S3_REGION", "ru-central1")
LOCAL_PATH = Path(os.getenv("LOCAL_PATH", "data/listings.csv"))

def get_s3_client():

    access_key_id = os.getenv('AWS_ACCESS_KEY_ID') or os.getenv('KEY_ID')
    secret_access_key = os.getenv('AWS_SECRET_ACCESS_KEY') or os.getenv('ACCESS_KEY')

    kwargs = {'endpoint_url': S3_ENDPOINT_URL,
              'region_name': S3_REGION}

    if access_key_id and secret_access_key:

        kwargs['aws_access_key_id'] = access_key_id
        kwargs['aws_secret_access_key'] = secret_access_key

    return boto3.client('s3', **kwargs)

def read_s3_csv(bucket, key):
    
    """Читаем CSV из S3 и возвращаем DataFrame."""

    s3_client = get_s3_client()

    response = s3_client.get_object(Bucket=bucket, Key=key)

    return pd.read_csv(response["Body"])

def read_data(bucket, key, local_path=None):
    
    try:

        return read_s3_csv(bucket, key)

    except (BotoCoreError, ClientError, OSError) as err:

        print(f'Ошибка при чтении файла - "({type(err).__name__}): {err}", попробуем открыть локальный файл.')

        if local_path is None:
            raise

        return pd.read_csv(local_path)

def metric_row(name, model, features, answers):

    pred = model.predict(features)

    y_true_array = np.asarray(answers)
    y_pred_array = np.asarray(pred)

    # если 0 вдруг в знаменателе
    non_zero = y_true_array != 0

    mape = (float(mean_absolute_percentage_error(y_true_array[non_zero], y_pred_array[non_zero]))
            if np.any(non_zero)

             else np.nan)

    mdape = (float(np.median(np.abs((y_true_array[non_zero] - y_pred_array[non_zero]) / y_true_array[non_zero])))
             if np.any(non_zero)

             else np.nan)

    return {'name': name,
            'rmse': float(root_mean_squared_error(y_true_array, y_pred_array)),
            'mae': float(mean_absolute_error(y_true_array, y_pred_array)),
            'mdae': float(median_absolute_error(y_true_array, y_pred_array)),
            'mape': mape,
            'mdape': mdape,
            'r2': float(r2_score(y_true_array, y_pred_array))}

TRAIN_DATE = '2026-03-21'
VAL_DATE = '2026-06-19'
TEST_DATE = '2026-09-17'

def build_pipeline(max_depth=7, min_samples_leaf=1):
    
    """Собраем Pipeline."""

    preprocessor = ColumnTransformer(
    transformers=[('numeric',
                   Pipeline([('fill', SimpleImputer(strategy='median')),
                             ('scale', StandardScaler())]),
                   numeric_columns),

                  ('categorical',
                   Pipeline([('fill', SimpleImputer(strategy='constant', fill_value='missing')),
                             ('encode', OneHotEncoder(handle_unknown='ignore', sparse_output=False))]),
                   category_columns)],
                 remainder='drop')

    return Pipeline([('features', FunctionTransformer(features_processing, validate=False)),
                     ('prep', preprocessor),
                     ('model', Log1pTargetRegressor(DecisionTreeRegressor(max_depth=max_depth,
                                                                          min_samples_leaf=min_samples_leaf,
                                                                          random_state=RANDOM_STATE)))])

def split_by_snapshot(airbnb_df):
    
    """Очистка данных и разбиение по дате снимка."""

    clean_df = airbnb_df.drop_duplicates().dropna(subset=['price']).copy()

    snap_dates = pd.to_datetime(clean_df['snapshot_date'])

    splits = {}
    
    for name, date in [('train', TRAIN_DATE), ('val', VAL_DATE), ('test', TEST_DATE)]:
        
        mask = snap_dates == pd.Timestamp(date)
        splits[name] = (clean_df.loc[mask, raw_feature_columns].copy(),
                        clean_df.loc[mask, 'price'].astype(float).copy())

    return splits

def load_splits():
    
    return split_by_snapshot(read_data(S3_BUCKET, S3_KEY, LOCAL_PATH))

def main():

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

    model_path = MODEL_PATH

    final_pipeline = build_pipeline(max_depth=7)

    splits = load_splits()
    X_train_raw, y_train = splits['train']
    X_val_raw, y_val = splits['val']
    X_test_raw, y_test = splits['test']

    final_pipeline.fit(X_train_raw, y_train)

    with model_path.open('wb') as f:
        
        pickle.dump(final_pipeline, f)

    with model_path.open('rb') as f:
        
        loaded_pipeline = pickle.load(f)

    val_metrics = metric_row('val_loaded', loaded_pipeline, X_val_raw, y_val)
    test_metrics = metric_row('test_loaded', loaded_pipeline, X_test_raw, y_test)

    print(pd.DataFrame([val_metrics, test_metrics]).round(3).to_string(index=False))
    print(f'Модель сохранена в {model_path}')

if __name__ == '__main__':
    
    main()
