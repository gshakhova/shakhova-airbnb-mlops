"""Чтение и подготовка данных на небольшом наборе, S3 подменяем mock-объектом."""

import io
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest
from botocore.exceptions import ClientError

import train
from airbnb_common import (category_columns, 
                           features_processing, 
                           numeric_columns,
                           raw_feature_columns, 
                           to_frame)

def test_read_data_from_mocked_s3(raw_listings, monkeypatch):

    # вместо настоящего boto3-клиента — MagicMock
    csv_bytes = raw_listings.to_csv(index=False).encode()
    fake_s3 = MagicMock()
    fake_s3.get_object.return_value = {"Body": io.BytesIO(csv_bytes)}
    monkeypatch.setattr(train, "get_s3_client", lambda: fake_s3)

    result = train.read_data("test-bucket", "prepared/listings.csv")

    fake_s3.get_object.assert_called_once_with(Bucket="test-bucket", Key="prepared/listings.csv")
    assert result.shape == raw_listings.shape
    assert list(result.columns) == list(raw_listings.columns)

def test_read_data_falls_back_to_local_csv(raw_listings, monkeypatch, tmp_path):

    fake_s3 = MagicMock()
    fake_s3.get_object.side_effect = ClientError({"Error": {"Code": "AccessDenied", "Message": "no access"}}, "GetObject")
    monkeypatch.setattr(train, "get_s3_client", lambda: fake_s3)

    local_path = tmp_path / "listings.csv"
    raw_listings.to_csv(local_path, index=False)

    result = train.read_data("test-bucket", "prepared/listings.csv", local_path)

    assert fake_s3.get_object.called

    pd.testing.assert_frame_equal(result, pd.read_csv(local_path))

def test_read_data_without_local_copy_raises(monkeypatch):

    fake_s3 = MagicMock()
    fake_s3.get_object.side_effect = ClientError({"Error": {"Code": "NoSuchKey", "Message": "not found"}}, "GetObject")
    monkeypatch.setattr(train, "get_s3_client", lambda: fake_s3)

    with pytest.raises(ClientError):

        train.read_data("test-bucket", "missing.csv", local_path=None)

def test_split_by_snapshot(raw_listings):
    
    splits = train.split_by_snapshot(raw_listings)

    assert set(splits) == {"train", "val", "test"}

    X_train, y_train = splits["train"]

    assert len(X_train) == len(y_train) == 19
    assert len(splits["val"][0]) == 20
    assert len(splits["test"][0]) == 20

    for X, y in splits.values():

        assert list(X.columns) == raw_feature_columns  # лишний id не попал
        assert y.dtype == float
        assert y.notna().all()
        assert X["snapshot_date"].nunique() == 1

def test_features_processing(raw_listings):

    before = raw_listings.copy(deep=True)
    features = features_processing(raw_listings[raw_feature_columns])

    assert list(features.columns) == numeric_columns + category_columns
    assert len(features) == len(raw_listings)

    # дата снимка, месяц и квартал
    first = features.iloc[0]

    assert first["snapshot_month"] == 3
    assert first["snapshot_quarter"] == 1

    np.testing.assert_array_equal(features["bathrooms_isna"],
                                  raw_listings["bathrooms"].isna().astype(int))

    assert (features["distance_from_center_km"] >= 0).all()

    # исходная таблица не изменилась
    pd.testing.assert_frame_equal(raw_listings, before)

def test_distance_from_center():

    rows = pd.DataFrame({"latitude": [51.5074, 51.5174],
                         "longitude": [-0.1278, -0.1278],
                         "accommodates": [2, 2], "bathrooms": [1.0, 1.0], "bedrooms": [1.0, 1.0],
                         "beds": [1.0, 1.0], "minimum_nights": [1.0, 1.0],
                         "snapshot_date": ["2026-03-21", "2026-03-21"],
                         "neighbourhood_cleansed": ["Westminster"] * 2,
                         "property_type": ["Entire rental unit"] * 2,
                         "room_type": ["Entire home/apt"] * 2})

    distance = features_processing(rows)["distance_from_center_km"]

    np.testing.assert_allclose(distance, [0.0, 1.112], atol=1e-3)

def test_to_frame_turns_none_into_nan(listing_json):

    row = dict(listing_json, bathrooms=None)

    df = to_frame([row])

    assert list(df.columns) == raw_feature_columns
    assert df.shape == (1, len(raw_feature_columns))
    assert np.isnan(df.loc[0, "bathrooms"])
    assert df["bathrooms"].dtype == float
