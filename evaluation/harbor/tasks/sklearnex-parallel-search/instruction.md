<!--
Copyright contributors to the oneDAL project
SPDX-License-Identifier: Apache-2.0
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
