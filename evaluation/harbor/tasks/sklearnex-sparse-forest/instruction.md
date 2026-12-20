<!--
Copyright contributors to the oneDAL project
SPDX-License-Identifier: Apache-2.0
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
