import numpy as np
import pandas as pd
import pytest

CATEGORICAL = {
    "job": ["admin.", "blue-collar", "technician", "services", "unknown"],
    "marital": ["married", "single", "divorced", "unknown"],
    "education": ["university.degree", "high.school", "basic.9y", "unknown"],
    "default": ["no", "unknown", "yes"],
    "housing": ["yes", "no", "unknown"],
    "loan": ["yes", "no", "unknown"],
    "contact": ["cellular", "telephone"],
    "month": ["may", "jun", "jul", "aug", "nov"],
    "day_of_week": ["mon", "tue", "wed", "thu", "fri"],
    "poutcome": ["nonexistent", "failure", "success"],
}


@pytest.fixture
def bank_df():
    """A small synthetic frame with the same columns as bank-additional-full.csv."""
    rng = np.random.default_rng(0)
    n = 2000
    df = pd.DataFrame({name: rng.choice(values, n) for name, values in CATEGORICAL.items()})
    df["age"] = rng.integers(18, 90, n)
    df["duration"] = rng.integers(0, 2000, n)
    df["campaign"] = rng.integers(1, 20, n)
    df["pdays"] = rng.choice([999, 3, 6], n, p=[0.9, 0.05, 0.05])
    df["previous"] = rng.integers(0, 4, n)
    df["emp.var.rate"] = rng.choice([-1.8, 1.1, 1.4], n)
    df["cons.price.idx"] = rng.normal(93.5, 0.5, n)
    df["cons.conf.idx"] = rng.normal(-40, 4, n)
    df["euribor3m"] = rng.normal(3.6, 1.7, n)
    df["nr.employed"] = rng.normal(5167, 70, n)
    # About 11% positives, loosely tied to two features so models have something to learn.
    score = -2.6 + 1.2 * (df["poutcome"] == "success") - 0.3 * df["euribor3m"] + 1.0
    p = 1 / (1 + np.exp(-score))
    df["y"] = np.where(rng.random(n) < p, "yes", "no")
    return df
