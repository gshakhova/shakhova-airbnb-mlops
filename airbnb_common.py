'''Общий код для обучения (train.py) и API (app.py)'''

import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, clone

RANDOM_STATE = 42
CHARING_CROSS_LAT, CHARING_CROSS_LON = 51.5074, -0.1278

ARTIFACTS_DIR = Path(os.getenv("ARTIFACTS_DIR", "/app/artifacts"))
MODEL_PATH = Path(os.getenv("MODEL_PATH", str(ARTIFACTS_DIR / "model.pkl")))
MODEL_VERSION = os.getenv("MODEL_VERSION", "airbnb-price-dt-log1p-v1")

raw_feature_columns = ['latitude',
                       'longitude',
                       'accommodates',
                       'bathrooms',
                       'bedrooms',
                       'beds',
                       'minimum_nights',
                       'snapshot_date',
                       'neighbourhood_cleansed',
                       'property_type',
                       'room_type']

raw_numeric_columns = ['latitude',
                       'longitude',
                       'accommodates',
                       'bathrooms',
                       'bedrooms',
                       'beds',
                       'minimum_nights']

numeric_impute_columns = ['bathrooms', 'bedrooms', 'beds', 'minimum_nights']

numeric_columns = ['latitude',
                   'longitude',
                   'distance_from_center_km',
                   'accommodates',
                   'bathrooms',
                   'bedrooms',
                   'beds',
                   'minimum_nights',
                   'snapshot_month',
                   'snapshot_quarter',
                   'bathrooms_isna',
                   'bedrooms_isna',
                   'beds_isna',
                   'minimum_nights_isna']

category_columns = ['neighbourhood_cleansed',
                    'property_type',
                    'room_type']

def calc_haversine_km(lat1, lon1, lat2, lon2):

    r = 6371.0

    lat1_r, lon1_r = np.radians(lat1), np.radians(lon1)
    lat2_r, lon2_r = np.radians(lat2), np.radians(lon2)

    diff_lat = lat2_r - lat1_r
    diff_lon = lon2_r - lon1_r

    theta = np.sin(diff_lat / 2.0) ** 2 + np.cos(lat1_r) * np.cos(lat2_r) * np.sin(diff_lon / 2.0) ** 2

    return 2 * r * np.arcsin(np.sqrt(theta))

def features_processing(df: pd.DataFrame) -> pd.DataFrame:

    clean_df = df.copy()

    snapshot_dt = pd.to_datetime(clean_df['snapshot_date'])
    clean_df['snapshot_month'] = snapshot_dt.dt.month
    clean_df['snapshot_quarter'] = snapshot_dt.dt.quarter
    clean_df['distance_from_center_km'] = calc_haversine_km(clean_df['latitude'],
                                                            clean_df['longitude'],
                                                            CHARING_CROSS_LAT,
                                                            CHARING_CROSS_LON)

    for column in numeric_impute_columns:
        
        clean_df[f'{column}_isna'] = clean_df[column].isna().astype(int)

    return clean_df[numeric_columns + category_columns]

class Log1pTargetRegressor(BaseEstimator, RegressorMixin):

    def __init__(self, regressor):
        self.regressor = regressor

    def fit(self, X, y):
        self.regressor_ = clone(self.regressor)
        self.regressor_.fit(X, np.log1p(y))
        return self

    def predict(self, X):
        pred_log = self.regressor_.predict(X)

        # возвращаем в первоначальную шкалу
        return np.clip(np.expm1(pred_log), 0.0, None)

def to_frame(rows: list[dict]) -> pd.DataFrame:
    
    '''DataFrame из JSON-объектов'''

    df = pd.DataFrame(rows, columns=raw_feature_columns)

    for column in raw_numeric_columns:
        
        df[column] = pd.to_numeric(df[column], errors='coerce').astype(float)

    df['snapshot_date'] = df['snapshot_date'].astype(str)

    return df
