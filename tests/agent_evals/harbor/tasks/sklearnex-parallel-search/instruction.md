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

# Propagate a training policy to model selection workers

A training job uses a sklearnex forest inside scikit-learn's `GridSearchCV`.
On GPU hosts the team allows unsupported operations to move to the CPU.
They use the same job on CPU hosts. A check in `search.py` confirms this
policy in the parent process, but the CV workers see a different setting.

Repair `search.tune(X, y)` so it returns the fitted search. Keep the
candidates, scorer, three folds and `n_jobs=2` process-based search.
Keep one thread per forest. The scorer must still check the actual
sklearnex configuration in each worker. Restore the caller's config
when the function returns. Use public interfaces from the installed
packages. Keep the policy check in `fallback_policy_score`.
