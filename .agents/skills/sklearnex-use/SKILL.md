---
name: sklearnex-use
description: Integrate or troubleshoot Extension for scikit-learn (sklearnex) in user code. Use for patching or migrating sklearn applications, diagnosing oneDAL acceleration and fallback, configuring CPU or GPU execution, or using sklearnex pipelines and incremental estimators.
---

<!--
  ~ Copyright contributors to the oneDAL project
  ~
  ~ Licensed under the Apache License, Version 2.0 (the "License");
  ~ you may not use this file except in compliance with the License.
  ~ You may obtain a copy of the License at
  ~
  ~     http://www.apache.org/licenses/LICENSE-2.0
  ~
  ~ Unless required by applicable law or agreed to in writing, software
  ~ distributed under the License is distributed on an "AS IS" BASIS,
  ~ WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
  ~ See the License for the specific language governing permissions and
  ~ limitations under the License.
-->

# Use Extension for scikit-learn

Use the APIs available in the application's interpreter. The distribution is
`scikit-learn-intelex` and the import is `sklearnex`. For version or import
issues, check `python -m pip show scikit-learn scikit-learn-intelex` and consult
the [installation guide](https://uxlfoundation.github.io/scikit-learn-intelex/latest/installation.html).
For linked documentation, prefer the Markdown version when the page advertises
an alternate link with type `text/markdown`. Otherwise use the linked HTML.

- **Integrate or scope acceleration.** Use direct imports when you own the
  estimator construction. For existing sklearn imports, find the exact patch
  name with `sklearnex.get_patch_names()` and patch before binding the estimator
  inside the consumer. See [Patching and launch](references/patching.md) for
  scripts, notebooks, and process boundaries.
- **Verify acceleration or diagnose fallback.** Run the affected method with
  `SKLEARNEX_VERBOSE=INFO`. A patched class can still fall back on an individual
  call. Preserve the caller's metric, weights, and input representation. See
  [Dispatch and devices](references/dispatch.md) for reasons and GPU setup.
- **Compose estimators.** With a directly imported sklearnex estimator
  inside process-based `GridSearchCV`, call `patch_sklearn(name=[], verbose=False)`
  before the search to patch configuration helpers. Keep `config_context`
  around `search.fit` and verify the option inside a worker. See
  [Pipelines and workers](references/pipelines.md) for details, pandas output,
  and loading fitted pipelines.
- **Process streams or resume training.** For preview
  `sklearnex.preview.decomposition.IncrementalPCA`, buffer early batches
  until the first `partial_fit` gets at least `n_components` rows. Feed
  later non-empty batches, including a short tail, on versions that support
  them. For a CPU checkpoint, load a trusted
  `sklearnex.linear_model.IncrementalLinearRegression` if present, call
  `partial_fit` with the newest batch and its original target shape, and
  persist the estimator. See [Incremental training](references/incremental.md).

Use the reference for the task at hand. Verify the requested behavior with the
real estimator method, input type, and process or device used by the application.
