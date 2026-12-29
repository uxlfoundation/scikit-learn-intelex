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

# Keep sample weights when accelerating segmentation

Our segmentation code accepts positive per-row weights. The current
implementation ignores them. Update `segments.train_segments` to use
accelerated sklearnex KMeans fitting when weights are omitted. For weighted
requests, preserve the exact weighted objective. If the installed sklearnex
cannot predict after a weighted fit, use scikit-learn KMeans for that path.

Return a fitted estimator that can predict cluster assignments for new rows
in both cases. Keep the signature, inputs, cluster count, seed, and single
initialization unchanged.
