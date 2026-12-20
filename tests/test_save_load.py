"""Сохранение и загрузка Pipeline."""

import pickle

import numpy as np

def test_pickle_roundtrip(trained_pipeline, train_data, tmp_path):

    X, _ = train_data
    path = tmp_path / "model.pkl"

    with path.open("wb") as file:

        pickle.dump(trained_pipeline, file)

    with path.open("rb") as file:

        restored = pickle.load(file)

    assert path.is_file()

    np.testing.assert_array_equal(restored.predict(X), trained_pipeline.predict(X))

def test_pickle_has_no_main_references(model_file):

    # регрессионный тест (идея из лекции)
    restored = pickle.loads(model_file.read_bytes())

    assert restored.named_steps["features"].func.__module__ == "airbnb_common"
    assert type(restored.named_steps["model"]).__module__ == "airbnb_common"
