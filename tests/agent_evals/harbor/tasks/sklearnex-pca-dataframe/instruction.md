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

# Return named pandas features from accelerated PCA

The existing feature extraction function fits PCA from a pandas DataFrame
and applies it to a separate scoring DataFrame. Downstream joins need
the index from each input and the standard scikit-learn output column
names (`pca0`, `pca1`, and so on). Update `features.fit_and_project` so it
returns pandas DataFrames in the existing tuple order and uses accelerated
PCA on CPU for both splits. Use a full SVD and keep the formula unchanged.
A caller may construct an unrelated transformer in the same process,
so keep the scikit-learn global configuration and unrelated transforms
unchanged.
