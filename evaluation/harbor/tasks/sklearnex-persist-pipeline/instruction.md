<!--
Copyright contributors to the oneDAL project
SPDX-License-Identifier: Apache-2.0
-->

# Share a fitted regression pipeline with a batch job

Training and batch prediction run in separate Python processes with the
same installed package versions. The current app trains a model in
`train.py` but saves only the final estimator. `predict.py` expects a
fitted pipeline; we need the saved artifact to carry the same imputation
and scaling used in training.

Fix `train.train(X, y, model_path)` to return the fitted pipeline and
write a joblib artifact at `model_path`. The pipeline must impute each
feature by its training median, standardize the features, and fit
sklearnex's linear regression. Keep the CLI contract
`python predict.py MODEL INPUT.npy OUTPUT.npy`. The prediction process
has the fitted artifact and unlabeled inputs with possible missing values.
It must load the saved model and predict without refitting.
