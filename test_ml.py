import pytest
import os
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split



from ml.data import process_data
from ml.model import (
    compute_model_metrics,
    inference,
    load_model,
    performance_on_categorical_slice,
    save_model,
    train_model,
)


@pytest.fixture(scope="module")
def census_data():
    """Load a small sample of the census data for testing."""
    project_path = os.path.dirname(os.path.abspath(__file__))
    data_path = os.path.join(project_path, "data", "census.csv")
    return pd.read_csv(data_path)



@pytest.fixture(scope="module")
def train_test(census_data):
    """Split into train/test and process for reuse across tests."""
    cat_features = [
        "workclass", "education", "marital-status", "occupation",
        "relationship", "race", "sex", "native-country",
    ]
    from sklearn.model_selection import train_test_split
    train, test = train_test_split(census_data, test_size=0.20, random_state=42)
    X_train, y_train, encoder, lb = process_data(
        train, categorical_features=cat_features, label="salary", training=True
    )
    X_test, y_test, _, _ = process_data(
        test, categorical_features=cat_features, label="salary",
        training=False, encoder=encoder, lb=lb
    )
    return {
        "X_train": X_train, "y_train": y_train,
        "X_test": y_test, "y_test": y_test,
        "encoder": encoder, "lb": lb,
        "cat_features": cat_features,
    }


def test_process_data_returns_expected_types(train_test):
    """process_data should return numpy arrays for X and y."""
    train, _ = train_test_split(
        pd.read_csv(Path(__file__).parent / "data" / "census.csv"),
        test_size=0.2, random_state=42
    )
    X, y, encoder, lb = process_data(
        train, categorical_features=train_test["cat_features"],
        label="salary", training=True
    )
    assert isinstance(X, np.ndarray), "X should be a numpy array"
    assert isinstance(y, np.ndarray), "y should be a numpy array"
    assert encoder is not None, "encoder should not be None"



def test_model_is_logistic_regression(train_test):
    """The trained model should be a LogisticRegression instance."""
    model = train_model(train_test["X_train"], train_test["y_train"])
    assert isinstance(model, LogisticRegression), (
        f"Expected LogisticRegression, got {type(model).__name__}"
    )



def test_labels_are_binary(train_test):
    """y_train and y_test should contain only 0 or 1."""
    for label_name, labels in [("y_train", train_test["y_train"]), ("y_test", train_test["y_test"])]:
        unique = np.unique(labels)
        assert set(unique).issubset({0, 1}), (
            f"{label_name} should be binary {{0, 1}}, got {unique}"
        )
