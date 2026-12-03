import numpy as np
import pandas as pd
import pytest

from pathlib import Path

from src.preprocessing.load_data import load_data
from src.preprocessing.clean_data import clean_data
from src.preprocessing.encode_data import encode_data
from src.preprocessing.outliers import handle_outliers
from src.preprocessing.split_data import split_data
from src.preprocessing.scale_data import scale_data
from src.preprocessing.prepare_data import prepare_data

from src.model import (
    train_model,
    evaluate_model,
    save_model,
    load_model,
    predict,
)


# Donnees communes pour les tests du modele
@pytest.fixture
def sample_data():
    x = np.array([[0, 0], [1, 1], [2, 2], [3, 3]])
    y = np.array([0, 0, 1, 1])
    return x, y


@pytest.fixture
def trained_model(sample_data):
    x, y = sample_data
    return train_model(x, y)


# 1. Tests de load_data
def test_load_data_normal(tmp_path):
    path = tmp_path / "data.csv"
    data = pd.DataFrame({"Age": [25, 30]})
    data.to_csv(path, index=False)

    result = load_data(path)

    pd.testing.assert_frame_equal(result, data)


def test_load_data_missing(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_data(tmp_path / "missing.csv")


# 2. Tests de clean_data
def test_clean_data_normal():
    data = pd.DataFrame(
        {
            "RowNumber": [1, 2],
            "CustomerId": [100, 200],
            "Surname": ["A", "B"],
            "Age": [25, 30],
        }
    )

    result = clean_data(data)

    assert list(result.columns) == ["Age"]
    assert len(result) == 2


def test_clean_data_limit():
    data = pd.DataFrame(
        {
            "RowNumber": [1, 2, 3],
            "CustomerId": [100, 200, 300],
            "Surname": ["A", "B", "C"],
            "Age": [25, 25, np.nan],
        }
    )

    result = clean_data(data)

    assert len(result) == 1
    assert not result.isna().any().any()


# 3. Tests de encode_data
def test_encode_data_normal():
    data = pd.DataFrame(
        {
            "Gender": ["Female", "Male"],
            "Geography": ["France", "Germany"],
        }
    )

    result = encode_data(data)

    assert result["Gender"].tolist() == [0, 1]
    assert result["Geography_France"].tolist() == [1, 0]
    assert result["Geography_Germany"].tolist() == [0, 1]


def test_encode_data_unknown_gender():
    data = pd.DataFrame(
        {
            "Gender": ["Unknown"],
            "Geography": ["France"],
        }
    )

    result = encode_data(data)

    assert pd.isna(result["Gender"].iloc[0])


# 4. Tests de handle_outliers
def test_handle_outliers_normal():
    data = pd.DataFrame(
        {
            "CreditScore": [600, 650, 700, 750, 800],
            "Age": [20, 30, 40, 50, 60],
            "Balance": [100, 200, 300, 400, 500],
            "EstimatedSalary": [1000, 2000, 3000, 4000, 5000],
        }
    )

    result = handle_outliers(data.copy())

    pd.testing.assert_frame_equal(result, data, check_dtype=False)


def test_handle_outliers_limit():
    data = pd.DataFrame(
        {
            "CreditScore": [600, 600, 600, 600, 10000],
            "Age": [30, 30, 30, 30, 200],
            "Balance": [100, 100, 100, 100, 10000],
            "EstimatedSalary": [1000, 1000, 1000, 1000, 99999],
        }
    )

    result = handle_outliers(data)

    assert result["CreditScore"].max() == 600
    assert result["Age"].max() == 30
    assert result["Balance"].max() == 100
    assert result["EstimatedSalary"].max() == 1000


# 5. Tests de split_data
def test_split_data_normal():
    data = pd.DataFrame(
        {
            "Age": range(10),
            "Exited": [0, 1] * 5,
        }
    )

    x_train, x_test, y_train, y_test = split_data(data)

    assert len(x_train) == 8
    assert len(x_test) == 2
    assert len(y_train) == 8
    assert len(y_test) == 2
    assert "Exited" not in x_train.columns


def test_split_data_missing_target():
    data = pd.DataFrame({"Age": [20, 30]})

    with pytest.raises(KeyError):
        split_data(data)


# 6. Tests de scale_data
def test_scale_data_normal(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    x_train = np.array([[1], [2], [3]])
    x_test = np.array([[4], [5]])

    train, test = scale_data(x_train, x_test)

    assert np.allclose(train.mean(axis=0), 0)
    assert np.allclose(train.std(axis=0), 1)
    assert test.shape == (2, 1)
    assert Path("scaler.joblib").exists()


def test_scale_data_constant(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    x_train = np.array([[5], [5], [5]])
    x_test = np.array([[5]])

    train, test = scale_data(x_train, x_test)

    assert np.allclose(train, 0)
    assert np.allclose(test, 0)


# 7. Tests de prepare_data
def test_prepare_data_normal(tmp_path, monkeypatch):
    data = pd.DataFrame(
        {
            "RowNumber": range(10),
            "CustomerId": range(100, 110),
            "Surname": ["Client"] * 10,
            "CreditScore": range(600, 610),
            "Age": range(20, 30),
            "Balance": range(100, 110),
            "EstimatedSalary": range(1000, 1010),
            "Gender": ["Female", "Male"] * 5,
            "Geography": ["France", "Germany"] * 5,
            "Exited": [0, 1] * 5,
        }
    )

    path = tmp_path / "data.csv"
    data.to_csv(path, index=False)

    monkeypatch.chdir(tmp_path)

    x_train, x_test, y_train, y_test = prepare_data(path)

    assert len(x_train) == 8
    assert len(x_test) == 2
    assert len(y_train) == 8
    assert len(y_test) == 2
    assert np.isfinite(x_train).all()
    assert np.isfinite(x_test).all()


def test_prepare_data_missing(tmp_path):
    with pytest.raises(FileNotFoundError):
        prepare_data(tmp_path / "missing.csv")


# 8. Tests de train_model
def test_train_model_normal(sample_data):
    x, y = sample_data

    model = train_model(x, y)

    assert model.n_estimators == 100
    assert len(model.estimators_) == 100


def test_train_model_empty():
    with pytest.raises(ValueError):
        train_model(np.empty((0, 2)), np.array([]))


# 9. Tests de evaluate_model
def test_evaluate_model_normal(trained_model, sample_data):
    x, y = sample_data

    accuracy = evaluate_model(trained_model, x, y)

    assert accuracy == 1.0


def test_evaluate_model_limit(trained_model, sample_data):
    x, y = sample_data

    with pytest.raises(ValueError):
        evaluate_model(trained_model, x, y[:2])


# 10. Tests de save_model
def test_save_model_normal(trained_model, tmp_path):
    path = tmp_path / "model.joblib"

    save_model(trained_model, path)

    assert path.exists()


def test_save_model_invalid_path(trained_model, tmp_path):
    path = tmp_path / "missing_folder" / "model.joblib"

    with pytest.raises(FileNotFoundError):
        save_model(trained_model, path)


# 11. Tests de load_model
def test_load_model_normal(trained_model, sample_data, tmp_path):
    path = tmp_path / "model.joblib"
    save_model(trained_model, path)

    model = load_model(path)
    x, _ = sample_data

    assert np.array_equal(
        model.predict(x),
        trained_model.predict(x),
    )


def test_load_model_missing(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_model(tmp_path / "missing.joblib")


# 12. Tests de predict
def test_predict_normal(trained_model, sample_data):
    x, y = sample_data

    predictions = predict(trained_model, x)

    assert np.array_equal(predictions, y)


def test_predict_invalid_features(trained_model):
    with pytest.raises(ValueError):
        predict(trained_model, np.array([[1, 2, 3]]))
