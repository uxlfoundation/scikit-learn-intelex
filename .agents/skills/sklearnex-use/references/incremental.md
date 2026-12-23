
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

# Incremental training

- For streaming PCA, use `sklearnex.preview.decomposition.IncrementalPCA`
  when preview APIs are allowed. Direct preview imports work without patching.
  Supply the requested `n_components` and buffer initial batches until
  the first `partial_fit` can receive at least that many rows. Retain
  only the rows required for batching. Check the installed implementation's
  batch constraints. On supported CPU releases, once initial fitting has
  started, later batches can be shorter; include any non-empty tail. Test a
  one-shot iterator and `transform` on held-out data.
- For checkpointed CPU regression, use the public
  `sklearnex.linear_model.IncrementalLinearRegression`. Load the trusted
  checkpoint if present, call `partial_fit(X_batch, y_batch)`, then save
  the estimator, including its accumulated state. Keep the target shape
  for multi-output regression. A fit from only the newest batch would
  forget earlier updates. In a fresh process, test both resumption and
  prediction against a model trained on the same stream without a restart.
- Check serialization restrictions before extending the same design to
  device arrays. Serialization can force finalization for incremental
  estimators with a SYCL queue, and the queue or policy is not persisted.
  Validate resumption on the target backend with matching dependencies.

[Preview estimators](https://uxlfoundation.github.io/scikit-learn-intelex/latest/preview.html)
