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

# Use the contract distance metric for a neighbor service

Our nearest-neighbor service supports contracts for Euclidean and correlation
distance. The existing implementation silently treats all requests as
Euclidean. Update `retrieval.query_neighbors` to use the requested
metric and Extension for scikit-learn. Preserve the two returned arrays
(distances, row indices). Do not change the metric to get acceleration.

Use accelerated fit for dense Euclidean data. For correlation, let
sklearnex fall back to scikit-learn with the same metric. Operators use
the `SKLEARNEX_VERBOSE=INFO` fit log to distinguish the two paths. Handle
both float32 and float64 on CPU and keep the public function signature.
