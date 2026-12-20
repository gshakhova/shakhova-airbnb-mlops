"""Общие фикстуры для тестов, pytest сам находит этот файл - фикстуры доступны всем тестам в папке tests/
без импорта.
"""

import pickle

import numpy as np
import pandas as pd
import pytest

from airbnb_common import raw_feature_columns
from train import TEST_DATE, TRAIN_DATE, VAL_DATE, build_pipeline

@pytest.fixture

def raw_listings():

    """Таблица в формате prepared/listings.csv - по 20 строк на каждую дату снимка."""

    rng = np.random.default_rng(42)
    n = 60

    # 60 строк генерируются случайно через np.random.default_rng(42)
    df = pd.DataFrame({"id": np.arange(n),  
                       "latitude": rng.uniform(51.45, 51.55, n),
                       "longitude": rng.uniform(-0.25, 0.0, n),
                       "accommodates": rng.integers(1, 7, n),
                       "bathrooms": rng.choice([1.0, 1.5, 2.0, np.nan], n),
                       "bedrooms": rng.choice([1.0, 2.0, 3.0, np.nan], n),
                       "beds": rng.choice([1.0, 2.0, 3.0], n),
                       "minimum_nights": rng.choice([1.0, 2.0, 5.0, 30.0], n),
                       "snapshot_date": np.repeat([TRAIN_DATE, VAL_DATE, TEST_DATE], n // 3),
                       "neighbourhood_cleansed": rng.choice(["Westminster", "Camden", "Hackney"], n),
                       "property_type": rng.choice(["Entire rental unit", "Private room in home"], n),
                       "room_type": rng.choice(["Entire home/apt", "Private room"], n)})
    
    df["price"] = (40 + 30 * df["accommodates"] + rng.normal(0, 10, n)).round(0)

    # дубликат строки и пропуск в цене, для эксперимента
    df.loc[1, "price"] = np.nan
    df = pd.concat([df, df.iloc[[0]]], ignore_index=True)

    return df

@pytest.fixture

def train_data(raw_listings):

    """Признаки и цена для обучения маленького Pipeline."""

    clean = raw_listings.dropna(subset=["price"]).drop_duplicates()

    return clean[raw_feature_columns].copy(), clean["price"].astype(float)

@pytest.fixture

def trained_pipeline(train_data):

    """Тот же Pipeline, что в train.py, но обученный на 59 строках."""

    X, y = train_data

    return build_pipeline(max_depth=3).fit(X, y)

@pytest.fixture

def model_file(trained_pipeline, tmp_path):

    path = tmp_path / "model.pkl"

    with path.open("wb") as file:

        pickle.dump(trained_pipeline, file)

    return path

@pytest.fixture

def listing_json():

    return {"latitude": 51.5111,
            "longitude": -0.19825,
            "accommodates": 2,
            "bathrooms": 1.0,
            "bedrooms": 1.0,
            "beds": 1.0,
            "minimum_nights": 4,
            "snapshot_date": "2026-09-17",
            "neighbourhood_cleansed": "Kensington and Chelsea",
            "property_type": "Entire rental unit",
            "room_type": "Entire home/apt"}
