import numpy as np
import pytest
from sklearn.base import is_classifier
from sklearn.pipeline import Pipeline

from tests._scaffold import load

pytestmark = pytest.mark.m2


def _xy(df):
    return df.drop(columns=["y"]), (df["y"] == "yes").astype(int).to_numpy()


# ---- split -----------------------------------------------------------------

def test_split_returns_four_parts_that_cover_the_data(bank_df):
    X_train, X_test, y_train, y_test = load("m2", "split")(bank_df)
    assert len(X_train) == len(y_train) and len(X_test) == len(y_test)
    assert len(X_train) + len(X_test) == len(bank_df), "Rows were lost or duplicated in the split"
    assert 0.1 <= len(X_test) / len(bank_df) <= 0.35, "Test share should be somewhere between 10% and 35%"


def test_split_has_no_row_in_both_sets(bank_df):
    X_train, X_test, _, _ = load("m2", "split")(bank_df)
    assert set(X_train.index).isdisjoint(set(X_test.index)), "The same row is in train and test"


def test_split_is_stratified(bank_df):
    _, _, y_train, y_test = load("m2", "split")(bank_df)
    rate = lambda y: np.mean(np.asarray(y) == "yes") if np.asarray(y).dtype.kind in "OUT" else np.mean(y)
    assert abs(rate(y_train) - rate(y_test)) < 0.01, (
        "Positive rate differs between train and test. With rare positives you want a stratified split."
    )


def test_split_is_reproducible(bank_df):
    a = load("m2", "split")(bank_df)[1].index.tolist()
    b = load("m2", "split")(bank_df)[1].index.tolist()
    assert a == b, "Two calls gave different test sets. Fix the random seed."


def test_target_is_not_among_the_features(bank_df):
    X_train, _, _, _ = load("m2", "split")(bank_df)
    assert "y" not in X_train.columns, "The target column is still inside X"


# ---- pipeline --------------------------------------------------------------

def test_pipeline_is_an_unfitted_sklearn_pipeline_ending_in_a_classifier():
    pipe = load("m2", "pipeline")()
    assert isinstance(pipe, Pipeline), "Return a sklearn.pipeline.Pipeline so preprocessing travels with the model"
    assert is_classifier(pipe), "The last step should be a classifier"


def test_pipeline_fits_on_raw_data(bank_df):
    X, y = _xy(bank_df)
    pipe = load("m2", "pipeline")()
    pipe.fit(X, y)  # raw strings and "unknown" values go straight in
    proba = pipe.predict_proba(X)
    assert proba.shape == (len(X), 2)


def test_pipeline_ignores_duration(bank_df):
    """The leakage test. If shuffling `duration` changes predictions, the model is using it."""
    X, y = _xy(bank_df)
    pipe = load("m2", "pipeline")()
    pipe.fit(X, y)
    before = pipe.predict_proba(X)[:, 1]
    shuffled = X.copy()
    shuffled["duration"] = np.random.default_rng(1).permutation(shuffled["duration"].to_numpy())
    after = pipe.predict_proba(shuffled)[:, 1]
    assert np.allclose(before, after), "Predictions changed when `duration` was shuffled: it is leaking into the model"


def test_pipeline_survives_a_category_it_never_saw(bank_df):
    X, y = _xy(bank_df)
    pipe = load("m2", "pipeline")()
    pipe.fit(X, y)
    odd = X.head(5).copy()
    odd["job"] = "astronaut"
    pipe.predict_proba(odd)  # must not raise


def test_pipeline_preprocessing_is_learned_inside_the_pipeline(bank_df):
    """Fit on half the rows only. If this works on raw data, encoding and scaling are inside the pipeline."""
    X, y = _xy(bank_df)
    half = len(X) // 2
    pipe = load("m2", "pipeline")()
    pipe.fit(X.iloc[:half], y[:half])
    pipe.predict_proba(X.iloc[half:])
