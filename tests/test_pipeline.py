import numpy as np
import pytest

from airbnb_common import Log1pTargetRegressor, category_columns, numeric_columns
from train import build_pipeline

def test_pipeline_steps():

    pipeline = build_pipeline()

    assert list(pipeline.named_steps) == ["features", "prep", "model"]
    assert isinstance(pipeline.named_steps["model"], Log1pTargetRegressor)

def test_transform_without_nan(trained_pipeline, train_data):

    X, _ = train_data

    # все шаги, кроме модели
    transformed = trained_pipeline[:-1].transform(X)

    assert X.isna().any().any()
    assert transformed.shape[0] == len(X)
    assert transformed.shape[1] > len(numeric_columns)
    assert np.isfinite(transformed).all()

def test_onehot_ignores_unknown_category(trained_pipeline, train_data):

    X, _ = train_data
    sample = X.iloc[: 2].copy()
    sample["neighbourhood_cleansed"] = "Unknown borough"

    predictions = trained_pipeline.predict(sample)

    assert predictions.shape == (2, )

@pytest.mark.parametrize("n_rows", [1, 5, 20])

def test_prediction_count(trained_pipeline, train_data, n_rows):

    X, _ = train_data
    sample = X.iloc[:n_rows]

    predictions = trained_pipeline.predict(sample)

    assert predictions.shape == (n_rows,)
    assert np.isfinite(predictions).all()
    assert (predictions >= 0).all()  # цена после expm1 + clip не отрицательна

def test_batch_matches_single(trained_pipeline, train_data):

    X, _ = train_data
    sample = X.iloc[:5]

    batch = trained_pipeline.predict(sample)
    single = [trained_pipeline.predict(sample.iloc[[i]])[0] for i in range(len(sample))]

    np.testing.assert_allclose(batch, single)

def test_log1p_target_regressor_returns_original_scale():
    
    # ответ в исходных единицах - рубли/фунты
    from sklearn.dummy import DummyRegressor

    X = np.zeros((4, 1))
    y = np.array([100.0, 100.0, 100.0, 100.0])

    model = Log1pTargetRegressor(DummyRegressor()).fit(X, y)

    np.testing.assert_allclose(model.predict(X), y)
    np.testing.assert_allclose(model.regressor_.predict(X), np.log1p(y))
