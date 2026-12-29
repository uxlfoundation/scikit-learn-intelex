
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

# Dispatch and devices

For the affected operation, set `SKLEARNEX_VERBOSE=INFO` before Python starts.
The `sklearnex` logger reports the backend for a method such as
`DBSCAN.fit` or `RandomForestClassifier.predict`. Use `DEBUG` for the
condition checks that blocked acceleration. When returning a diagnostic from a
long-lived app, capture messages from the `sklearnex` logger for that call and
method, and remove any temporary handler and restore the logging level in
`finally`. Keep diagnostics off stdout when it carries structured results.

Support varies with estimator, method, parameters, device, and array type. Check
the [supported algorithms](https://uxlfoundation.github.io/scikit-learn-intelex/latest/algorithms.html)
and reproduce the exact call. Fit and predict can use different backends for the
same instance. For example, check a forest's dense and CSR predictions
separately. Pass through the requested distance metric and forward
`sample_weight` to `fit`, even if that causes fallback. Preserve the
original representation, avoid densifying CSR to force acceleration, and
compare outputs with stock sklearn using an appropriate tolerance or metric.
If acceleration is required only for supported cases, test those alongside
the expected fallback cases.

GPU execution uses the same Python import and also requires the
`scikit-learn-intelex-gpu` package and a working Intel GPU runtime. With
`dpctl` installed, `python -m dpctl --full-list` lists detected devices.
Use `sklearnex.config_context(target_offload="gpu")` around the actual call
for host arrays and check the method log for its device. For device arrays,
check queue placement and the Array API support of the operation. Confirm
whether host or sklearn fallback is permitted before changing
`allow_fallback_to_host` or `allow_sklearn_after_onedal`.

[Verbose mode](https://uxlfoundation.github.io/scikit-learn-intelex/latest/verbose.html) ·
[GPU setup](https://uxlfoundation.github.io/scikit-learn-intelex/latest/oneapi-gpu.html) ·
[Array API support](https://uxlfoundation.github.io/scikit-learn-intelex/latest/array_api.html)
