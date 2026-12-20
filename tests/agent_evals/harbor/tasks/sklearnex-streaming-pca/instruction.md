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

# Fit a projection from a one-shot stream

A feature pipeline projects wide records to a smaller matrix. Inputs
arrive as a one-shot iterator of NumPy batches, and the old
`projection.fit_projection` concatenates the entire training split.
The final batch may contain fewer rows than the requested components.

Complete `fit_projection(batches, n_components)` so it returns a fitted
sklearnex incremental PCA model. Consume batches once with memory
bounded by a small number of batches and use incremental updates.
All rows must contribute, including those in short batches. There
are always enough rows overall and at least as many features as
components. The fitted model must accept `transform(X)` on new dense
data. The extension is already installed and its preview APIs are
allowed for this job.
