import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

from tests._scaffold import load

pytestmark = pytest.mark.m3


def _data():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(600, 3))
    true_w, true_b = np.array([2.0, -1.0, 0.5]), -0.3
    p = 1 / (1 + np.exp(-(X @ true_w + true_b)))
    y = (rng.random(600) < p).astype(int)
    return X, y


def test_returns_weights_and_bias_of_the_right_shape():
    X, y = _data()
    w, b = load("m3", "scratch_logreg")(X, y)
    assert np.asarray(w).shape == (3,), "w should have one weight per feature"
    assert np.ndim(b) == 0, "b should be a single number"


def test_is_written_in_numpy_not_sklearn():
    import inspect

    src = inspect.getsource(inspect.getmodule(load("m3", "scratch_logreg")))
    assert "LogisticRegression" not in src and "SGDClassifier" not in src, (
        "This milestone is the from-scratch version. Keep scikit-learn's models out of this file."
    )


def test_agrees_with_sklearn():
    X, y = _data()
    w, b = load("m3", "scratch_logreg")(X, y)
    ref = LogisticRegression(C=1e6).fit(X, y)  # effectively unregularised
    ref_w = ref.coef_[0]
    cosine = np.dot(w, ref_w) / (np.linalg.norm(w) * np.linalg.norm(ref_w))
    assert cosine > 0.98, f"Your weights point in a different direction from sklearn's (cosine {cosine:.3f})"
    mine = ((X @ w + b) > 0).astype(int)
    assert np.mean(mine == ref.predict(X)) > 0.97, "Your predictions disagree with sklearn's on more than 3% of rows"


def test_has_actually_converged():
    X, y = _data()
    w, b = load("m3", "scratch_logreg")(X, y)
    ref = LogisticRegression(C=1e6).fit(X, y)
    assert np.linalg.norm(w - ref.coef_[0]) < 0.25 and abs(b - ref.intercept_[0]) < 0.25, (
        "Right direction, wrong size: more steps or a larger learning rate"
    )
