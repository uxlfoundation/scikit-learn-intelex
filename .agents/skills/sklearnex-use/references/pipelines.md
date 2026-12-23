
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

# Pipelines and workers

- If a directly imported sklearnex estimator runs in `GridSearchCV` or
  another sklearn meta-estimator with joblib workers, a parent
  `sklearnex.config_context` alone may leave workers on default settings.
  Call `sklearnex.patch_sklearn(name=[], verbose=False)` before the search
  to patch the configuration and joblib helpers without replacing estimator
  classes. Keep the context around `search.fit` and verify the intended
  setting inside a worker with the application's actual parallel backend.
  Install the helper patch at the application's process boundary, since
  exiting the config context restores option values only.
- For a pandas output contract, use the transformer's
  `set_output(transform="pandas")` when supported. Keep the DataFrame as
  input to fit and transform so sklearn can retain the input index and
  generate feature names. Keep configuration local to the estimator or its
  context. Verify both training and inference output and check the backend
  with the actual solver, dtype, and input representation.
- For batch inference, save the entire fitted `sklearn.pipeline.Pipeline`
  with `joblib.dump` when the application uses joblib. Include fitted
  preprocessing and the sklearnex estimator. Load a trusted artifact in a
  fresh process with matching dependencies and call `predict` with the
  original input contract. Exercise the loader as well as the training
  process to check importability and preprocessing state.

[Configuration contexts](https://uxlfoundation.github.io/scikit-learn-intelex/latest/config-contexts.html)
