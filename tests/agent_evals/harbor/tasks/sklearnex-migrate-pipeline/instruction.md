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

# Accelerate the training entry point

A training service already uses a scikit-learn pipeline from
`pipeline.py`. An attempted migration in `runner.py` broke startup.
Fix `runner.train(X, y)` so callers get the same fitted pipeline shape
and its random forest uses the installed scikit-learn extension.

The service also imports PCA from scikit-learn later in the same process.
Limit the patch to the random forest; PCA must still resolve to the
original scikit-learn implementation. Keep `pipeline.py` using its
existing scikit-learn imports so it can still run on hosts where the
extension is unavailable.

The verifier starts a fresh process, calls `train` on its own data,
checks the resulting estimator, and runs predictions.
