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

# Investigate the scoring worker's sparse path

The worker in `scoring.py` trains one random forest on dense data.
Production can send either dense NumPy arrays or CSR matrices to
`score(model, X)`. The current worker coerces sparse requests before
calling the model and reports accelerated inference for every request.

Update `scoring.py` to pass each representation through unchanged.
Keep `train(X, y)` returning the fitted sklearnex model. Add
`evaluate(model, X)` returning a dict with `predictions` (a NumPy array)
and `backend` (either `"onedal"` or `"scikit-learn"`) for that **predict**
call. Keep `score` returning only predictions for existing callers.
Obtain the backend from a runtime observation of the call. Do not
retrain or switch to a different model to serve sparse requests.

The verifier calls both public functions using the same model and unseen data.
