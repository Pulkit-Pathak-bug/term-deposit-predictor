import pytest

from tests._scaffold import need, readme, results


def _models():
    return need(results(), "models")


@pytest.mark.m4
def test_cross_validation_was_five_fold_and_reports_spread():
    for name, m in _models().items():
        assert m.get("n_folds", 0) >= 5, f"{name}: use at least 5 folds"
        assert "cv_roc_auc_std" in m and "cv_pr_auc_std" in m, f"{name}: report the spread, not only the mean"


@pytest.mark.m4
def test_dummy_baseline_is_recorded_and_looks_like_a_dummy():
    d = need(results(), "dummy")
    assert 0.45 <= d["cv_roc_auc_mean"] <= 0.55, "A dummy classifier should sit at about 0.5 ROC-AUC"


@pytest.mark.m4
def test_a_threshold_was_chosen_on_purpose():
    t = need(results(), "threshold")
    assert 0 < t["value"] < 1 and t["value"] != 0.5, "Pick a threshold from the PR curve, not the default 0.5"
    assert 0 < t["precision"] <= 1 and 0 < t["recall"] <= 1


@pytest.mark.m5
def test_permutation_importance_recorded_without_duration():
    top = need(results(), "permutation_importance_top5")
    assert len(top) == 5
    assert "duration" not in top, "duration should not be in the model at all"


@pytest.mark.m6
def test_four_model_families_compared():
    assert len(_models()) >= 4, "Need logistic regression, a tree, a random forest and gradient boosting"


@pytest.mark.m6
def test_every_model_beats_the_dummy_on_pr_auc():
    dummy = need(results(), "dummy")["cv_pr_auc_mean"]
    for name, m in _models().items():
        assert m["cv_pr_auc_mean"] > dummy, f"{name} does not beat the dummy baseline"


@pytest.mark.m6
def test_scores_are_believable():
    for name, m in _models().items():
        assert 0.5 < m["cv_roc_auc_mean"] < 0.9, (
            f"{name}: ROC-AUC {m['cv_roc_auc_mean']} without `duration` is outside the believable range. "
            "Above 0.9 almost always means a leak."
        )


@pytest.mark.m6
def test_duration_experiment_shows_the_leak():
    with_duration = need(results(), "with_duration")["cv_roc_auc_mean"]
    best = max(m["cv_roc_auc_mean"] for m in _models().values())
    assert with_duration > best + 0.03, "The with-duration score should be clearly higher. That gap IS the finding."


@pytest.mark.m7
def test_test_set_was_touched_once():
    t = need(results(), "test")
    assert t["times_evaluated"] == 1, "Be honest in this field. More than once means the test score is no longer clean."
    assert t["model"] in _models()


@pytest.mark.m7
def test_time_ordered_split_reported():
    assert 0.5 < need(results(), "time_split")["roc_auc"] < 1


@pytest.mark.m7
def test_readme_covers_the_checklist():
    text = readme()
    for word in ["roc-auc", "pr-auc", "duration", "licen", "reproduce", "next"]:
        assert word in text, f'README does not mention "{word}" yet'


@pytest.mark.m7
@pytest.mark.target
def test_target_best_model_reaches_about_075():
    best = max(m["cv_roc_auc_mean"] for m in _models().values())
    assert best >= 0.75, "Estimate, not a rule. Well below 0.75 usually means a preprocessing bug."
