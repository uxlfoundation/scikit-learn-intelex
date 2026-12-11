.. Copyright contributors to the oneDAL project
..
.. Licensed under the Apache License, Version 2.0 (the "License");
.. you may not use this file except in compliance with the License.
.. You may obtain a copy of the License at
..
..     http://www.apache.org/licenses/LICENSE-2.0
..
.. Unless required by applicable law or agreed to in writing, software
.. distributed under the License is distributed on an "AS IS" BASIS,
.. WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
.. See the License for the specific language governing permissions and
.. limitations under the License.

Benchmark results and test configuration
========================================

The :doc:`overview chart <index>` shows speedups relative to original scikit-learn,
averaged across FP32 and FP64 workloads. Both plots use a logarithmic scale.
Higher values indicate larger speedups.

.. csv-table:: Training speedup
   :header: "Estimator or operation", "Speedup"

   ":obj:`DBSCAN.fit <sklearn.cluster.DBSCAN.fit>`", 3.0x
   ":obj:`ElasticNet.fit <sklearn.linear_model.ElasticNet.fit>`", 1.2x
   ":obj:`ExtraTreesClassifier.fit <sklearn.ensemble.ExtraTreesClassifier.fit>`", 7.7x
   ":obj:`ExtraTreesRegressor.fit <sklearn.ensemble.ExtraTreesRegressor.fit>`", 2.7x
   ":obj:`KMeans.fit <sklearn.cluster.KMeans.fit>`", 7.7x
   ":obj:`KNeighborsClassifier.fit <sklearn.neighbors.KNeighborsClassifier.fit>` (brute)", 2.2x
   ":obj:`KNeighborsClassifier.fit <sklearn.neighbors.KNeighborsClassifier.fit>` (kd_tree)", 4.0x
   ":obj:`KNeighborsRegressor.fit <sklearn.neighbors.KNeighborsRegressor.fit>` (brute)", 1.0x
   ":obj:`KNeighborsRegressor.fit <sklearn.neighbors.KNeighborsRegressor.fit>` (kd_tree)", 6.2x
   ":obj:`Lasso.fit <sklearn.linear_model.Lasso.fit>`", 1.1x
   ":obj:`LinearRegression.fit <sklearn.linear_model.LinearRegression.fit>`", 48.5x
   ":obj:`LogisticRegression.fit <sklearn.linear_model.LogisticRegression.fit>`", 6.3x
   ":obj:`NuSVC.fit <sklearn.svm.NuSVC.fit>`", 14.6x
   ":obj:`NuSVR.fit <sklearn.svm.NuSVR.fit>`", 11.7x
   ":obj:`PCA.fit <sklearn.decomposition.PCA.fit>`", 1.7x
   ":obj:`RandomForestClassifier.fit <sklearn.ensemble.RandomForestClassifier.fit>`", 10.1x
   ":obj:`RandomForestRegressor.fit <sklearn.ensemble.RandomForestRegressor.fit>`", 9.0x
   ":obj:`Ridge.fit <sklearn.linear_model.Ridge.fit>`", 15.2x
   ":obj:`SVC.fit <sklearn.svm.SVC.fit>`", 14.6x
   ":obj:`SVR.fit <sklearn.svm.SVR.fit>`", 28.8x
   ":obj:`TSNE.fit <sklearn.manifold.TSNE.fit>`", 5.8x
   ":obj:`train_test_split <sklearn.model_selection.train_test_split>`", 1.8x

.. csv-table:: Inference speedup
   :header: "Estimator or operation", "Speedup"

   ":obj:`ElasticNet.predict <sklearn.linear_model.ElasticNet.predict>`", 1.1x
   ":obj:`ExtraTreesClassifier.predict <sklearn.ensemble.ExtraTreesClassifier.predict>`", 6.9x
   ":obj:`ExtraTreesClassifier.predict_proba <sklearn.ensemble.ExtraTreesClassifier.predict_proba>`", 6.8x
   ":obj:`ExtraTreesRegressor.predict <sklearn.ensemble.ExtraTreesRegressor.predict>`", 3.4x
   ":obj:`KMeans.predict <sklearn.cluster.KMeans.predict>`", 24.6x
   ":obj:`KNeighborsClassifier.predict <sklearn.neighbors.KNeighborsClassifier.predict>` (brute)", 3.6x
   ":obj:`KNeighborsClassifier.predict <sklearn.neighbors.KNeighborsClassifier.predict>` (kd_tree)", 137.8x
   ":obj:`KNeighborsClassifier.predict_proba <sklearn.neighbors.KNeighborsClassifier.predict_proba>` (brute)", 3.4x
   ":obj:`KNeighborsClassifier.predict_proba <sklearn.neighbors.KNeighborsClassifier.predict_proba>` (kd_tree)", 29.7x
   ":obj:`KNeighborsRegressor.predict <sklearn.neighbors.KNeighborsRegressor.predict>` (brute)", 1.9x
   ":obj:`KNeighborsRegressor.predict <sklearn.neighbors.KNeighborsRegressor.predict>` (kd_tree)", 153.3x
   ":obj:`Lasso.predict <sklearn.linear_model.Lasso.predict>`", 1.1x
   ":obj:`LinearRegression.predict <sklearn.linear_model.LinearRegression.predict>`", 5.5x
   ":obj:`LogisticRegression.predict <sklearn.linear_model.LogisticRegression.predict>`", 3.1x
   ":obj:`NuSVC.predict <sklearn.svm.NuSVC.predict>`", 377.7x
   ":obj:`NuSVR.predict <sklearn.svm.NuSVR.predict>`", 395.8x
   ":obj:`PCA.transform <sklearn.decomposition.PCA.transform>`", 3.3x
   ":obj:`RandomForestClassifier.predict <sklearn.ensemble.RandomForestClassifier.predict>`", 6.9x
   ":obj:`RandomForestClassifier.predict_proba <sklearn.ensemble.RandomForestClassifier.predict_proba>`", 6.7x
   ":obj:`RandomForestRegressor.predict <sklearn.ensemble.RandomForestRegressor.predict>`", 4.1x
   ":obj:`Ridge.predict <sklearn.linear_model.Ridge.predict>`", 4.9x
   ":obj:`SVC.predict <sklearn.svm.SVC.predict>`", 236.3x
   ":obj:`SVR.predict <sklearn.svm.SVR.predict>`", 330.5x

Intel tested on June 1, 2026, using a single node with two 6th Gen Intel Xeon 6767P CPU
sockets (one used), 64 cores per socket, microcode 0x10003a2, Hyper-Threading enabled
(physical cores only), Turbo enabled, and sub-NUMA clustering enabled (four NUMA nodes).
Memory was 1024 GB (16 × 64 GB DDR5 at 8800 MT/s). The system ran Ubuntu 24.04.3 LTS
(kernel 6.8.0-47-generic), Python 3.12.13, NumPy 2.4.4, pandas 3.0.2, SciPy 1.17.1,
scikit-learn 1.8.0, and scikit-learn-intelex 2026.0.0.
Benchmarks used the command prefix ``numactl --physcpubind=0-63 --membind=0,1``.

Results vary by use, configuration, and other factors, and testing may predate some
publicly available updates. See the `Intel Performance Index <https://www.intel.com/PerformanceIndex>`__.

`Benchmark code <https://github.com/IntelPython/scikit-learn_bench>`__
