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
implementation ignores them. Make `segments.train_segments` fit a
sklearnex KMeans estimator with the requested cluster count and seed.
Keep the exact weighted objective when weights are provided and use
accelerated fitting when weights are omitted. Return the fitted estimator
so callers can predict cluster assignments for new rows. Keep inputs
unchanged and use one initialization as the starter does.
