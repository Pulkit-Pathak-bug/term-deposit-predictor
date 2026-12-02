# Recall questions

Answer from memory, out loud or on paper, before reading below the `?`.

Why must the scaler be fitted inside the cross-validation fold rather than on the full dataset?
?
Fitting on all rows lets statistics from the validation rows shape the training features, so the score is optimistic. Inside a pipeline it is refitted on each training fold only.

Why is `duration` a leak in this dataset?
?
Call length is only known after the call, and the outcome is known at the same moment. A model that needs it can't be used to choose whom to call.

When do you prefer PR-AUC to ROC-AUC?
?
When positives are rare and you care about them. ROC-AUC is flattered by the large pool of easy negatives; PR-AUC is not.

What is the difference between bagging and boosting?
?
Bagging trains many independent models on resampled data and averages them, cutting variance. Boosting trains models in sequence, each fitting the errors of the ones before, cutting bias.

What does `stratify=y` do in `train_test_split`, and why use it here?
?
It keeps the class proportions the same in both splits. With about 11% positives, an unstratified split can leave too few positives in the test set.
