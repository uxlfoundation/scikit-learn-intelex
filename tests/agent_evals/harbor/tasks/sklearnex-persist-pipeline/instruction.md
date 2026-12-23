<!--
Copyright contributors to the oneDAL project

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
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
