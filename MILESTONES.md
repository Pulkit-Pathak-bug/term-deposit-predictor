# Project 1 milestones: term-deposit predictor

Run one milestone's checks with `pytest -m m2` (swap the number). Skipped means "not declared yet".

- [ ] **M1, pandas rebuild and EDA (15 h).** Declare `[m1] eda_notebook`. Checks: notebook saved with outputs, 5+ plots, 150+ words of your own observations.
- [ ] **M2, honest split and pipeline (6 h).** Declare `[m2] split` and `[m2] pipeline`. Checks: stratified, reproducible, no overlap; preprocessing inside the pipeline; shuffling `duration` changes nothing; unseen categories don't crash.
- [ ] **M3, logistic regression from scratch (6 h).** Declare `[m3] scratch_logreg`. Checks: NumPy only, agrees with scikit-learn, has converged.
- [ ] **M4, metrics and cross-validation (6 h).** Write `results.json`. Checks: 5 folds with spread, dummy baseline recorded, a threshold chosen on purpose.
- [ ] **M5, trees and forests (6 h).** Checks: permutation importance top 5 recorded.
- [ ] **M6, gradient boosting (6 h).** Checks: four model families, all beat the dummy, scores believable, with-duration gap recorded.
- [ ] **M7, final run and README (5 h).** Checks: test set touched once, time-ordered split reported, README complete.

`pytest -m target` checks my estimate of a good score (about 0.75 ROC-AUC). A miss means look for a bug.

The format of `results.json` is in `results.example.json`. Your script writes it; never type numbers in by hand.
