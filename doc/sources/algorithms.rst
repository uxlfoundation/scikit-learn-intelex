.. Copyright 2020 Intel Corporation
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

.. include:: substitutions.rst
.. _sklearn_algorithms:

####################
Supported Algorithms
####################

.. hint::
  While not every parameter or combination of parameters from estimators is supported in the
  |sklearnex|, attempting to perform an unsupported operation will by default result in executing
  code from stock |sklearn| when no accelerated routine is available (referred to as a *fallback*
  throughout the documentation), thereby ensuring that any valid |sklearn| workflow will continue
  working under patching.

  To verify whether accelerated routines are used for some operation or not, enable verbose mode.
  See :doc:`verbose` for details.

.. note::
  Beyond some parameter combinations from estimators not being supported, some features
  from |sklearn| are not supported as a whole - see :doc:`unsupported`.

The |sklearnex| offers accelerated versions of the following classes and functions from |sklearn|,
with some limitations described below:

on CPU
------

Classification
**************

.. list-table::
   :widths: 10 40 10 10
   :header-rows: 1
   :align: left

   * - Algorithm
     - Parameters
     - Data formats
     - Other limitations
   * - :obj:`sklearn.svm.SVC`
     - ``kernel`` must be one of [``"linear"``, ``"rbf"``, ``"poly"``, ``"sigmoid"``]
     - Negative weights are not supported.
     - ``probability=True`` is not supported with array API classes other than NumPy.
       It's not possible to get accelerated predictions out of a multi-class classifier
       that was fitted by falling back to scikit-learn.
   * - :obj:`sklearn.svm.NuSVC`
     - ``kernel`` must be one of [``"linear"``, ``"rbf"``, ``"poly"``, ``"sigmoid"``]
     - Negative weights are not supported.
     - ``probability=True`` is not supported with array API classes other than NumPy.
       It's not possible to get accelerated predictions out of a multi-class classifier
       that was fitted by falling back to scikit-learn.
   * - :obj:`sklearn.ensemble.RandomForestClassifier`
     - All parameters are supported except:

       - ``warm_start`` = `True`
       - ``ccp_alpha`` != `0`
       - ``criterion`` != `'gini'`
       - ``n_estimators`` > ``6024``
       - ``bootstrap`` = ``True`` and/or ``max_samples`` != ``None`` are not supported when there are sample weights
       - Non-integer ``max_samples`` larger than 1 or integer ``max_samples`` greater than number of rows, with ``bootstrap=True``
       - ``categorical_features`` != ``None``
     - Multi-output and sparse data are not supported. Missing values and infinite values are not supported.
     - Number of classes must be at least 2. Nothing will be printed if ``verbose > 0``.
   * - :obj:`sklearn.ensemble.ExtraTreesClassifier`
     - All parameters are supported except:

       - ``warm_start`` = `True`
       - ``ccp_alpha`` != `0`
       - ``criterion`` != `'gini'`
       - ``n_estimators`` > ``6024``
       - ``bootstrap`` = ``True`` and/or ``max_samples`` != ``None`` are not supported when there are sample weights
       - Non-integer ``max_samples`` larger than 1 or integer ``max_samples`` greater than number of rows, with ``bootstrap=True``
       - ``categorical_features`` != ``None``
     - Multi-output and sparse data are not supported. Missing values and infinite values are not supported.
     - Number of classes must be at least 2. Nothing will be printed if ``verbose > 0``.
   * - :obj:`sklearn.neighbors.KNeighborsClassifier`
     -
       - For ``algorithm`` == ``'kd_tree'``:

         all parameters except ``metric`` != ``'euclidean'`` or ``'minkowski'`` with ``p`` != ``2``
       - For ``algorithm`` == ``'brute'``:

         all parameters except ``metric`` not in [``'euclidean'``, ``'manhattan'``, ``'minkowski'``, ``'chebyshev'``, ``'cosine'``]

       ``algorithm`` == ``'ball_tree'`` is not supported.
     - Multi-output and sparse data are not supported.
     - Number of classes must be at least 2.
   * - :obj:`sklearn.linear_model.LogisticRegression`
     - All parameters are supported except:

       - ``solver`` not in [``'lbfgs'``, ``'newton-cg'``]
       - ``l1_ratio`` != ``0``
       - ``dual`` = ``True``
       - ``sample_weight`` != ``None``
       - ``class_weight`` != ``None``
       - Solver ``'newton-cg'`` with ``fit_intercept`` = ``False`` is not supported
     - Sparse data is not supported.
     - Solver ``'newton-cg'`` is **only** available in :doc:`preview mode <preview>`. **Important:** this estimator should not be used
       in parallel Python threads - for concurrent fits (e.g. from :obj:`sklearn.model_selection.GridSearchCV`),
       process-based parallelism should be used instead (default backend for :mod:`joblib`).
   * - :obj:`sklearn.linear_model.LogisticRegressionCV`
     - All parameters are supported except:

       - ``solver`` not in [``'lbfgs'``, ``'newton-cg'``]
       - ``l1_ratios`` not in [``0``, ``"warn"``]
       - ``dual`` = ``True``
       - ``sample_weight`` != ``None``
       - ``class_weight`` != ``None``
       - Solver ``'newton-cg'`` with ``fit_intercept`` = ``False`` is not supported
     - Sparse data is not supported.
     - Estimator is **only** available in :doc:`preview mode <preview>`.

Regression
**********

.. list-table::
   :widths: 10 30 20 10
   :header-rows: 1
   :align: left

   * - Algorithm
     - Parameters
     - Data formats
     - Other limitations
   * - :obj:`sklearn.svm.SVR`
     - ``kernel`` must be one of [``"linear"``, ``"rbf"``, ``"poly"``, ``"sigmoid"``]
     -
     - Negative weights are not supported.
   * - :obj:`sklearn.svm.NuSVR`
     - ``kernel`` must be one of [``"linear"``, ``"rbf"``, ``"poly"``, ``"sigmoid"``]
     -
     - Negative weights are not supported.
   * - :obj:`sklearn.ensemble.RandomForestRegressor`
     - All parameters are supported except:

       - ``warm_start`` = `True`
       - ``ccp_alpha`` != `0`
       - ``criterion`` != ``'squared_error'``
       - ``n_estimators`` > ``6024``
       - ``bootstrap`` = ``True`` and/or ``max_samples`` != ``None`` are not supported when there are sample weights
       - Non-integer ``max_samples`` larger than 1 or integer ``max_samples`` greater than number of rows, with ``bootstrap=True``
       - ``categorical_features`` != ``None``
     - Multi-output and sparse data are not supported. Missing values and infinite values are not supported.
     - Nothing will be printed if ``verbose > 0``.
   * - :obj:`sklearn.ensemble.ExtraTreesRegressor`
     - All parameters are supported except:

       - ``warm_start`` = `True`
       - ``ccp_alpha`` != `0`
       - ``criterion`` != ``'squared_error'``
       - ``n_estimators`` > ``6024``
       - ``bootstrap`` = ``True`` and/or ``max_samples`` != ``None`` are not supported when there are sample weights
       - Non-integer ``max_samples`` larger than 1 or integer ``max_samples`` greater than number of rows, with ``bootstrap=True``
       - ``categorical_features`` != ``None``
     - Multi-output and sparse data are not supported. Missing values and infinite values are not supported.
     - Nothing will be printed if ``verbose > 0``.
   * - :obj:`sklearn.neighbors.KNeighborsRegressor`
     -
       - For ``algorithm`` == ``'kd_tree'``:

         all parameters except ``metric`` != ``'euclidean'`` or ``'minkowski'`` with ``p`` != ``2``
       - For ``algorithm`` == ``'brute'``:

         all parameters except ``metric`` not in [``'euclidean'``, ``'manhattan'``, ``'minkowski'``, ``'chebyshev'``, ``'cosine'``]

       ``algorithm`` == ``'ball_tree'`` is not supported.
     - Multi-output and sparse data are not supported
     -
   * - :obj:`sklearn.linear_model.LinearRegression`
     - All parameters are supported except:

       - ``sample_weight`` != `None`
       - ``positive`` = `True` (this is supported through the class :obj:`sklearn.linear_model.ElasticNet`)
     - Only dense data is supported.
     - With ``fit_intercept=False`` and a single-target regression, the ``intercept_`` attribute will be a NumPy or array API scalar rather than a Python ``float``.
   * - :obj:`sklearn.linear_model.Ridge`
     - All parameters are supported except:

       - ``solver`` not in [``'auto'``, ``'cholesky'``]
       - ``sample_weight`` != `None`
       - ``positive`` = `True` (this is supported through the class :obj:`sklearn.linear_model.ElasticNet`)
       - ``alpha`` must be a scalar
     - Only dense data is supported.
     - The Cholesky solver might fall back to spectral decomposition when regularization is too low instead of erroring out, but the ``solver_`` attribute will still be reported as ``'cholesky'``. With ``fit_intercept=False`` and a single-target regression, the ``intercept_`` attribute will be a NumPy or array API scalar rather than a Python ``float``.
   * - :obj:`sklearn.linear_model.ElasticNet`
     - All parameters are supported except:

       - ``sample_weight`` != `None`
     - Sparse data is not supported.
     - Estimator is **only** available in :doc:`preview mode <preview>`.
   * - :obj:`sklearn.linear_model.Lasso`
     - All parameters are supported except:

       - ``sample_weight`` != `None`
     - Sparse data is not supported.
     - Estimator is **only** available in :doc:`preview mode <preview>`.

Clustering
**********

.. list-table::
   :widths: 10 30 20
   :header-rows: 1
   :align: left

   * - Algorithm
     - Parameters
     - Data formats
   * - :obj:`sklearn.cluster.KMeans`
     - All parameters are supported except:

       - ``algorithm`` != ``'lloyd'`` ('elkan' falls back to 'lloyd')
       - ``n_clusters`` = ``1``
       - ``verbose`` = ``True`` will only print results from the last iteration, and will only print
         inertia numbers, not 'convergence achieved' messages.
     - Sample weights are not supported.
   * - :obj:`sklearn.cluster.DBSCAN`
     - All parameters are supported except:

       - ``metric`` not in [``'euclidean'``, ``'l2'``, ``'manhattan'``, ``'l1'``, ``'cityblock'``, ``'chebyshev'``, ``'minkowski'``, ``'cosine'``]
       - ``metric`` = ``'minkowski'`` with a degree of ``None`` or below ``1``
       - non-empty ``metric_params``, except ``{'p': ...}`` with ``metric`` = ``'minkowski'``
       - ``algorithm`` not in [``'brute'``, ``'auto'``]
     - Only dense data is supported
   * - :obj:`sklearn.cluster.HDBSCAN`
     - All parameters are supported except:

       - ``metric`` not in [`'euclidean'`, `'manhattan'`, `'minkowski'`, `'chebyshev'`, `'cosine'`]
       - ``metric`` = `'cosine'` with ``algorithm`` not in [`'brute'`, `'auto'`]
       - ``metric_params`` with ``w`` (weighted Minkowski distance)
       - ``min_samples`` (``min_cluster_size`` if unset) larger than the number of samples with finite values

       Estimator is **only** available in :doc:`preview mode <preview>`.
     - Only dense data is supported

Dimensionality Reduction
************************

.. list-table::
   :widths: 10 40 10 10
   :header-rows: 1
   :align: left

   * - Algorithm
     - Parameters
     - Data formats
     - Other limitations
   * - :obj:`sklearn.decomposition.PCA`
     - All parameters are supported except:

       - ``svd_solver`` not in [`'full'`, `'covariance_eigh'`]
     - Sparse data is not supported
     - When using ``whiten=True``, components with singular values of zero or very close to zero might produce zero-valued transformations instead of noisy numbers.
   * - :obj:`sklearn.decomposition.IncrementalPCA`
     -
     - Sparse data is not supported
     - Estimator is **only** available in :doc:`preview mode <preview>`.
   * - :obj:`sklearn.manifold.TSNE`
     - All parameters are supported except:

       - ``metric`` != 'euclidean' or `'minkowski'` with ``p`` != `2`
       - ``n_components`` can only be `2`
       - ``method`` != ``"barnes_hut"``

     - Sparse data is not supported for the initialization and distance calculation stages.
     -

Anomaly Detection
*****************

.. list-table::
   :widths: 10 30 20
   :header-rows: 1
   :align: left

   * - Algorithm
     - Parameters
     - Data formats
   * - :obj:`sklearn.neighbors.LocalOutlierFactor`
     -
       - For ``algorithm`` == ``'kd_tree'``:

         all parameters except ``metric`` != ``'euclidean'`` or ``'minkowski'`` with ``p`` != ``2``
       - For ``algorithm`` == ``'brute'``:

         all parameters except ``metric`` not in [``'euclidean'``, ``'manhattan'``, ``'minkowski'``, ``'chebyshev'``, ``'cosine'``]

       ``algorithm`` == ``'ball_tree'`` is not supported.
     - Sparse data is not supported

Nearest Neighbors
*****************

.. note::
    Nearest neighbor classes for other tasks (e.g. :obj:`~sklearn.neighbors.KNeighborsClassifier`) are also supported,
    but are listed under their corresponding task section instead.

.. list-table::
   :widths: 10 30 20
   :header-rows: 1
   :align: left

   * - Algorithm
     - Parameters
     - Data formats
   * - :obj:`sklearn.neighbors.NearestNeighbors`
     -
       - For ``algorithm`` == ``'kd_tree'``:

         all parameters except ``metric`` != ``'euclidean'`` or ``'minkowski'`` with ``p`` != ``2``
       - For ``algorithm`` == ``'brute'``:

         all parameters except ``metric`` not in [``'euclidean'``, ``'manhattan'``, ``'minkowski'``, ``'chebyshev'``, ``'cosine'``]

       ``algorithm`` == ``'ball_tree'`` is not supported.
     - Sparse data is not supported

Other Tasks
***********

.. list-table::
   :widths: 10 40 10 10
   :header-rows: 1
   :align: left

   * - Algorithm
     - Parameters
     - Data formats
     - Other limitations
   * - :obj:`sklearn.covariance.EmpiricalCovariance`
     - All parameters are supported
     - Only dense data is supported
     -
   * - :obj:`sklearn.preprocessing.MaxAbsScaler`
     - All parameters are supported
     - Only dense data is supported.
     - Estimator is **only** available in :doc:`preview mode <preview>`. Infinite values are not supported.
   * - :obj:`sklearn.preprocessing.StandardScaler`
     - All parameters are supported
     - Only dense data is supported.
     - Estimator is **only** available in :doc:`preview mode <preview>`. Missing values,
       infinite values, non-numeric inputs, sample weights, and single-row inputs to
       :meth:`~sklearn.preprocessing.StandardScaler.fit` or a first
       :meth:`~sklearn.preprocessing.StandardScaler.partial_fit` are not supported.
       With |onedal| older than 2026.4, :meth:`~sklearn.preprocessing.StandardScaler.partial_fit`
       calls after the first one are not supported.
       Attributes computed on |onedal| from float32 data are float32 and accumulated in
       float32, so they are less precise than in |sklearn| when the absolute mean is
       much larger than the standard deviation.
   * - :obj:`sklearnex.basic_statistics.BasicStatistics`
     - All parameters are supported
     - Supported data formats:

       - Dense data
       - CSR sparse matrices
     - Sample weights are **not** supported for CSR data format
   * - :obj:`sklearn.model_selection.train_test_split`
     - All parameters are supported
     - Supported data formats:

       - Only dense data is supported
       - Only integer and 32/64-bits floating point types are supported
       - Data with more than 3 dimensions is not supported
       - Only ``np.ndarray``, ``pd.DataFrame`` and ``pd.Series`` inputs are supported.
     -
   * - :obj:`sklearn.metrics.pairwise_distances`
     - All parameters are supported except:

       - ``metric`` not in [`'cosine'`, `'correlation'`]
     - Supported data formats:

       - Only dense data is supported
       - ``Y`` must be `None`
       - Input dtype must be `np.float64`
     -
   * - :obj:`sklearn.metrics.roc_auc_score`
     - All parameters are supported except:

       - ``average`` != `None`
       - ``sample_weight`` != `None`
       - ``max_fpr`` != `None`
       - ``multi_class`` != `None`
     - Only binary ``y_true`` is supported
     -

on GPU
------
.. _sklearn_algorithms_gpu:

.. seealso:: :ref:`oneapi_gpu`

Classification
**************

.. list-table::
   :widths: 10 40 10 10
   :header-rows: 1
   :align: left

   * - Algorithm
     - Parameters
     - Data formats
     - Other limitations
   * - :obj:`sklearn.svm.SVC`
     - All parameters are supported except:

       - ``kernel`` not in [``"linear"``, ``"rbf"``]
       - ``class_weight`` != ``None``
       - ``probability`` != ``False`` (see limitations on this)
     - Only dense data is supported. Negative weights are not supported.
     - Only binary classification is supported. If passing ``probability=True``,
       under :ref:`target_offload <target_offload>`, the initial model will be
       fitted on GPU, but subsequent calibration will be done on CPU through |sklearn|;
       whereas if passing array API inputs with ``probability=True``, the whole
       procedure will fall back to |sklearn| on CPU.
   * - :obj:`sklearn.ensemble.RandomForestClassifier`
     - All parameters are supported except:

       - ``warm_start`` = `True`
       - ``ccp_alpha`` != `0`
       - ``criterion`` != `'gini'`
       - ``oob_score`` = `True`
       - ``sample_weight`` != `None`
       - ``n_estimators`` > ``6024``
       - ``bootstrap`` = ``True`` and/or ``max_samples`` != ``None`` are not supported when there are sample weights
       - Non-integer ``max_samples`` larger than 1 or integer ``max_samples`` greater than number of rows, with ``bootstrap=True``
       - ``categorical_features`` != ``None``
     - Multi-output and sparse data are not supported. Missing values and infinite values are not supported.
     - Number of classes must be at least 2. Nothing will be printed if ``verbose > 0``.
   * - :obj:`sklearn.ensemble.ExtraTreesClassifier`
     - All parameters are supported except:

       - ``warm_start`` = `True`
       - ``ccp_alpha`` != `0`
       - ``criterion`` != `'gini'`
       - ``oob_score`` = `True`
       - ``sample_weight`` != `None`
       - ``n_estimators`` > ``6024``
       - ``bootstrap`` = ``True`` and/or ``max_samples`` != ``None`` are not supported when there are sample weights
       - Non-integer ``max_samples`` larger than 1 or integer ``max_samples`` greater than number of rows, with ``bootstrap=True``
       - ``categorical_features`` != ``None``
     - Multi-output and sparse data are not supported. Missing values and infinite values are not supported.
     - Number of classes must be at least 2. Nothing will be printed if ``verbose > 0``.
   * - :obj:`sklearn.neighbors.KNeighborsClassifier`
     - All parameters are supported except:

       - ``algorithm`` != ``'brute'``
       - ``weights`` = ``'callable'``
       - ``metric`` not in [``'euclidean'``, ``'manhattan'``, ``'minkowski'``, ``'chebyshev'``, ``'cosine'``]
     - Only dense data is supported.
     - Number of classes must be at least 2.
       The following methods are not accelerated by |sklearnex| and will
       fall back to |sklearn| on CPU, returning NumPy arrays when using
       array API inputs:
       :meth:`~sklearn.neighbors.KNeighborsClassifier.radius_neighbors`,
       :meth:`~sklearn.neighbors.KNeighborsClassifier.radius_neighbors_graph`.
   * - :obj:`sklearn.linear_model.LogisticRegression`
     - All parameters are supported except:

       - ``solver`` != `'newton-cg'`
       - ``class_weight`` != `None`
       - ``sample_weight`` != `None`
       - ``dual`` = ``True``
       - ``intercept_scaling`` != `1`
       - ``warm_start`` = ``True``
       - ``l1_ratio`` != ``0``
     - No limitations.
     - Only binary classification is supported.

Regression
**********

.. list-table::
   :widths: 10 40 10 10
   :header-rows: 1
   :align: left

   * - Algorithm
     - Parameters
     - Data formats
     - Other limitations
   * - :obj:`sklearn.ensemble.RandomForestRegressor`
     - All parameters are supported except:

       - ``warm_start`` = `True`
       - ``ccp_alpha`` != `0`
       - ``criterion`` != ``'squared_error'``
       - ``oob_score`` = `True`
       - ``sample_weight`` != `None`
       - ``n_estimators`` > ``6024``
       - ``bootstrap`` = ``True`` and/or ``max_samples`` != ``None`` are not supported when there are sample weights
       - Non-integer ``max_samples`` larger than 1 or integer ``max_samples`` greater than number of rows, with ``bootstrap=True``
       - ``categorical_features`` != ``None``
       - Nothing will be printed if ``verbose > 0``
     - Multi-output and sparse data are not supported. Missing values and infinite values are not supported.
     -
   * - :obj:`sklearn.ensemble.ExtraTreesRegressor`
     - All parameters are supported except:

       - ``warm_start`` = `True`
       - ``ccp_alpha`` != `0`
       - ``criterion`` != ``'squared_error'``
       - ``oob_score`` = `True`
       - ``sample_weight`` != `None`
       - ``n_estimators`` > ``6024``
       - ``bootstrap`` = ``True`` and/or ``max_samples`` != ``None`` are not supported when there are sample weights
       - Non-integer ``max_samples`` larger than 1 or integer ``max_samples`` greater than number of rows, with ``bootstrap=True``
       - ``categorical_features`` != ``None``
       - Nothing will be printed if ``verbose > 0``
     - Multi-output and sparse data are not supported. Missing values and infinite values are not supported.
     -
   * - :obj:`sklearn.neighbors.KNeighborsRegressor`
     - All parameters are supported except:

       - ``algorithm`` != ``'brute'``
       - ``weights`` = ``'callable'``
       - ``metric`` not in [``'euclidean'``, ``'manhattan'``, ``'minkowski'``, ``'chebyshev'``, ``'cosine'``]
     - Only dense data is supported.
       The following methods are not accelerated by |sklearnex| and will
       fall back to |sklearn| on CPU, returning NumPy arrays when using
       array API inputs:
       :meth:`~sklearn.neighbors.KNeighborsRegressor.radius_neighbors`,
       :meth:`~sklearn.neighbors.KNeighborsRegressor.radius_neighbors_graph`.
     -
   * - :obj:`sklearn.linear_model.LinearRegression`
     - All parameters are supported except:

       - ``sample_weight`` != `None`
       - ``positive`` = `True`
     - Only dense data is supported.
     - With ``fit_intercept=False`` and a single-target regression, the ``intercept_`` attribute will be a NumPy or array API scalar rather than a Python ``float``.
   * - :obj:`sklearn.linear_model.Ridge`
     - All parameters are supported except:

       - ``solver`` not in [``'auto'``, ``'cholesky'``]
       - ``sample_weight`` != `None`
       - ``positive`` = `True`
       - ``alpha`` must be a scalar
     - Only dense data is supported.
     - With ``fit_intercept=False`` and a single-target regression, the ``intercept_`` attribute will be a NumPy or array API scalar rather than a Python ``float``.

Clustering
**********

.. list-table::
   :widths: 10 30 20
   :header-rows: 1
   :align: left

   * - Algorithm
     - Parameters
     - Data formats
   * - :obj:`sklearn.cluster.KMeans`
     - All parameters are supported except:

       - ``algorithm`` != ``'lloyd'`` ('elkan' falls back to 'lloyd')
       - ``n_clusters`` = ``1``
       - ``init`` = ``'k-means++'`` falls back to CPU
       - ``verbose`` = ``True`` will only print results from the last iteration, and will only print
         inertia numbers, not 'convergence achieved' messages.
     - Sample weights are not supported.
   * - :obj:`sklearn.cluster.DBSCAN`
     - All parameters are supported except:

       - ``metric`` not in [``'euclidean'``, ``'l2'``, ``'manhattan'``, ``'l1'``, ``'cityblock'``, ``'chebyshev'``, ``'minkowski'``, ``'cosine'``]
       - ``metric`` = ``'minkowski'`` with a degree of ``None`` or below ``1``
       - non-empty ``metric_params``, except ``{'p': ...}`` with ``metric`` = ``'minkowski'``
       - ``algorithm`` not in [``'brute'``, ``'auto'``]
     - Only dense data is supported
   * - :obj:`sklearn.cluster.HDBSCAN`
     - All parameters are supported except:

       - ``metric`` not in [`'euclidean'`, `'manhattan'`, `'minkowski'`, `'chebyshev'`, `'cosine'`]
       - ``metric`` = `'cosine'` with ``algorithm`` not in [`'brute'`, `'auto'`]
       - ``metric_params`` with ``w`` (weighted Minkowski distance)
       - ``min_samples`` (``min_cluster_size`` if unset) larger than the number of samples with finite values

       Estimator is **only** available in :doc:`preview mode <preview>`.
     - Only dense data is supported

Dimensionality Reduction
************************

.. list-table::
   :widths: 10 40 10 10
   :header-rows: 1
   :align: left

   * - Algorithm
     - Parameters
     - Data formats
     - Other limitations
   * - :obj:`sklearn.decomposition.PCA`
     - All parameters are supported except:

       - ``svd_solver`` not in [`'full'`, `'covariance_eigh'`]
     - Sparse data is not supported
     - When using ```whiten=True``, components with singular values of zero or very close to zero might produce zero-valued transformations instead of noisy numbers.
   * - :obj:`sklearn.decomposition.IncrementalPCA`
     -
     - Sparse data is not supported
     - Estimator is **only** available in :doc:`preview mode <preview>`. Additional parameter ``svd_solver`` (see :doc:`additional_parameters`) is not supported on GPU.

Anomaly Detection
*****************

.. list-table::
   :widths: 10 40 10 10
   :header-rows: 1
   :align: left

   * - Algorithm
     - Parameters
     - Data formats
     - Other limitations
   * - :obj:`sklearn.neighbors.LocalOutlierFactor`
     - All parameters are supported except:

       - ``algorithm`` != ``'brute'``
       - ``metric`` not in [``'euclidean'``, ``'manhattan'``, ``'minkowski'``, ``'chebyshev'``, ``'cosine'``]
     - Only dense data is supported
     - If using :doc:`target_offload <config-contexts>`, some computations outside of neighbor calculations (related to thresholds for outlierness) might happen on CPU.

Nearest Neighbors
*****************

.. note::
    Nearest neighbor classes for other tasks (e.g. :obj:`~sklearn.neighbors.KNeighborsClassifier`) are also supported,
    but are listed under their corresponding task section instead.

.. list-table::
   :widths: 10 30 20
   :header-rows: 1
   :align: left

   * - Algorithm
     - Parameters
     - Data formats
   * - :obj:`sklearn.neighbors.NearestNeighbors`
     - All parameters are supported except:

       - ``algorithm`` != ``'brute'``
       - ``metric`` not in [``'euclidean'``, ``'manhattan'``, ``'minkowski'``, ``'chebyshev'``, ``'cosine'``]
     - Only dense data is supported.
       The following methods are not accelerated by |sklearnex| and will
       fall back to |sklearn| on CPU, returning NumPy arrays when using
       array API inputs:
       :meth:`~sklearn.neighbors.NearestNeighbors.radius_neighbors`,
       :meth:`~sklearn.neighbors.NearestNeighbors.radius_neighbors_graph`.

Other Tasks
***********

.. list-table::
   :widths: 10 40 10 10
   :header-rows: 1
   :align: left

   * - Algorithm
     - Parameters
     - Data formats
     - Other limitations
   * - :obj:`sklearn.covariance.EmpiricalCovariance`
     - All parameters are supported
     - Only dense data is supported
     -
   * - :obj:`sklearn.preprocessing.MaxAbsScaler`
     - All parameters are supported
     - Only dense data is supported.
     - Estimator is **only** available in :doc:`preview mode <preview>`. Infinite values are not supported.
   * - :obj:`sklearn.preprocessing.StandardScaler`
     - All parameters are supported
     - Only dense data is supported.
     - Estimator is **only** available in :doc:`preview mode <preview>`. Missing values,
       infinite values, non-numeric inputs, sample weights, and single-row inputs to
       :meth:`~sklearn.preprocessing.StandardScaler.fit` or a first
       :meth:`~sklearn.preprocessing.StandardScaler.partial_fit` are not supported.
       With |onedal| older than 2026.4, :meth:`~sklearn.preprocessing.StandardScaler.partial_fit`
       calls after the first one are not supported.
       Attributes computed on |onedal| from float32 data are float32 and accumulated in
       float32, so they are less precise than in |sklearn| when the absolute mean is
       much larger than the standard deviation.
   * - :obj:`sklearnex.basic_statistics.BasicStatistics`
     - All parameters are supported
     - Supported data formats:

       - Dense data
       - CSR sparse matrices
     - Sample weights are **not** supported for CSR data format.

.. _spmd-support:

SPMD Support
------------

.. seealso:: :ref:`distributed`

Classification
**************

.. important::

    When using SPMD classifiers, each rank must have instances of every class in the supplied
    data, as they will encode the 'y' variable independently with no coordination.

.. list-table::
   :widths: 10 40 10 10
   :header-rows: 1
   :align: left

   * - Algorithm
     - Parameters & Methods
     - Data formats
     - Other limitations
   * - :obj:`sklearn.ensemble.RandomForestClassifier`
     - All parameters are supported except:

       - ``warm_start`` = `True`
       - ``ccp_alpha`` != `0`
       - ``criterion`` != `'gini'`
       - ``oob_score`` = `True`
       - ``sample_weight`` != `None`
       - ``n_estimators`` > ``6024``
       - ``bootstrap`` = ``True`` and/or ``max_samples`` != ``None`` are not supported when there are sample weights
       - Non-integer ``max_samples`` larger than 1 or integer ``max_samples`` greater than number of rows, with ``bootstrap=True``
       - ``categorical_features`` != ``None``
     - Multi-output and sparse data are not supported. Missing values and infinite values are not supported.
     - Number of classes must be at least 2. Nothing will be printed if ``verbose > 0``.
   * - :obj:`sklearn.ensemble.ExtraTreesClassifier`
     - All parameters are supported except:

       - ``warm_start`` = `True`
       - ``ccp_alpha`` != `0`
       - ``criterion`` != `'gini'`
       - ``oob_score`` = `True`
       - ``sample_weight`` != `None`
       - ``n_estimators`` > ``6024``
       - ``bootstrap`` = ``True`` and/or ``max_samples`` != ``None`` are not supported when there are sample weights
       - Non-integer ``max_samples`` larger than 1 or integer ``max_samples`` greater than number of rows, with ``bootstrap=True``
       - ``categorical_features`` != ``None``
     - Multi-output and sparse data are not supported. Missing values and infinite values are not supported.
     - Number of classes must be at least 2. Nothing will be printed if ``verbose > 0``.
   * - :obj:`sklearn.neighbors.KNeighborsClassifier`
     - All parameters are supported except:

       - ``algorithm`` != `'brute'`
       - ``weights`` = `'callable'`
       - ``metric`` not in [`'euclidean'`, `'manhattan'`, `'minkowski'`, `'chebyshev'`, `'cosine'`]
       - ``predict_proba`` method not supported
     - Only dense data is supported.
     - Number of classes must be at least 2.
   * - :obj:`sklearn.linear_model.LogisticRegression`
     - All parameters are supported except:

       - ``solver`` != `'newton-cg'`
       - ``class_weight`` != `None`
       - ``sample_weight`` != `None`
       - ``dual`` = ``True``
       - ``intercept_scaling`` != `1`
       - ``warm_start`` = ``True``
       - ``l1_ratio`` != ``0``
     - Method ``score`` is not supported.
     - Only binary classification is supported

Regression
**********

.. list-table::
   :widths: 10 40 10 10
   :header-rows: 1
   :align: left

   * - Algorithm
     - Parameters & Methods
     - Data formats
     - Other limitations
   * - :obj:`sklearn.ensemble.RandomForestRegressor`
     - All parameters are supported except:

       - ``warm_start`` = `True`
       - ``ccp_alpha`` != `0`
       - ``criterion`` != ``'squared_error'``
       - ``oob_score`` = `True`
       - ``sample_weight`` != `None`
       - ``n_estimators`` > ``6024``
       - ``bootstrap`` = ``True`` and/or ``max_samples`` != ``None`` are not supported when there are sample weights
       - Non-integer ``max_samples`` larger than 1 or integer ``max_samples`` greater than number of rows, with ``bootstrap=True``
       - ``categorical_features`` != ``None``
       - Nothing will be printed if ``verbose > 0``
     - Multi-output and sparse data are not supported. Missing values and infinite values are not supported.
     -
   * - :obj:`sklearn.ensemble.ExtraTreesRegressor`
     - All parameters are supported except:

       - ``warm_start`` = `True`
       - ``ccp_alpha`` != `0`
       - ``criterion`` != ``'squared_error'``
       - ``oob_score`` = `True`
       - ``sample_weight`` != `None`
       - ``n_estimators`` > ``6024``
       - ``bootstrap`` = ``True`` and/or ``max_samples`` != ``None`` are not supported when there are sample weights
       - Non-integer ``max_samples`` larger than 1 or integer ``max_samples`` greater than number of rows, with ``bootstrap=True``
       - ``categorical_features`` != ``None``
       - Nothing will be printed if ``verbose > 0``
     - Multi-output and sparse data are not supported. Missing values and infinite values are not supported.
     -
   * - :obj:`sklearn.neighbors.KNeighborsRegressor`
     - All parameters are supported except:

       - ``algorithm`` != `'brute'`
       - ``weights`` = `'callable'`
       - ``metric`` != `'euclidean'` or `'minkowski'` with ``p`` != `2`
     - Only dense data is supported
     -
   * - :obj:`sklearn.linear_model.LinearRegression`
     - All parameters are supported except:

       - ``sample_weight`` != `None`
       - ``positive`` = `True`
     - Only dense data is supported.
     - With ``fit_intercept=False`` and a single-target regression, the ``intercept_`` attribute will be a NumPy or array API scalar rather than a Python ``float``.

Clustering
**********

.. list-table::
   :widths: 10 30 20
   :header-rows: 1
   :align: left

   * - Algorithm
     - Parameters & Methods
     - Data formats
   * - :obj:`sklearn.cluster.KMeans`
     - All parameters are supported except:

       - ``algorithm`` != ``'lloyd'`` ('elkan' falls back to 'lloyd')
       - ``n_clusters`` = ``1``
       - ``init`` = `'k-means++'` falls back to CPU
       - ``verbose`` = ``True`` will only print results from the last iteration, and will only print
         inertia numbers, not 'convergence achieved' messages.
     - Sample weights are not supported.
   * - :obj:`sklearn.cluster.DBSCAN`
     - All parameters are supported except:

       - ``metric`` not in [``'euclidean'``, ``'l2'``, ``'manhattan'``, ``'l1'``, ``'cityblock'``, ``'chebyshev'``, ``'minkowski'``, ``'cosine'``]
       - ``metric`` = ``'minkowski'`` with a degree of ``None`` or below ``1``
       - non-empty ``metric_params``, except ``{'p': ...}`` with ``metric`` = ``'minkowski'``
       - ``algorithm`` not in [``'brute'``, ``'auto'``]
     - Only dense data is supported

Dimensionality Reduction
************************

.. list-table::
   :widths: 10 40 10 10
   :header-rows: 1
   :align: left

   * - Algorithm
     - Parameters & Methods
     - Data formats
     - Other limitations
   * - :obj:`sklearn.decomposition.PCA`
     - All parameters are supported except:

       - ``svd_solver`` not in [`'full'`, `'covariance_eigh'`]
     - Sparse data is not supported
     - When using ``whiten=True``, components with singular values of zero or very close to zero might produce zero-valued transformations instead of noisy numbers.
   * - :obj:`sklearn.decomposition.IncrementalPCA`
     - All parameters are supported except:

       - ``svd_solver`` not in [`'full'`, `'covariance_eigh'`]
     - Sparse data is not supported
     - Estimator is **only** available in :doc:`preview mode <preview>`.

Nearest Neighbors
*****************

.. note::
    Nearest neighbor classes for other tasks (e.g. :obj:`~sklearn.neighbors.KNeighborsClassifier`) are also supported,
    but are listed under their corresponding task section instead.

.. list-table::
   :widths: 10 30 20 20
   :header-rows: 1
   :align: left

   * - Algorithm
     - Parameters
     - Data formats
     - Other limitations
   * - :obj:`sklearn.neighbors.NearestNeighbors`
     - All parameters are supported except:

       - ``algorithm`` != `'brute'`
       - ``metric`` not in [`'euclidean'`, `'manhattan'`, `'minkowski'`, `'chebyshev'`, `'cosine'`]
     - Only dense data is supported
     - The following methods are not supported:

       - :meth:`~sklearn.neighbors.NearestNeighbors.radius_neighbors`,
       - :meth:`~sklearn.neighbors.NearestNeighbors.radius_neighbors_graph`.

Other Tasks
***********

.. list-table::
   :widths: 10 40 10 10
   :header-rows: 1
   :align: left

   * - Algorithm
     - Parameters
     - Data formats
     - Other limitations
   * - :obj:`sklearn.covariance.EmpiricalCovariance`
     - All parameters are supported
     - Only dense data is supported
     -
   * - :obj:`sklearn.preprocessing.MaxAbsScaler`
     - All parameters are supported
     - Only dense data is supported.
     - Infinite values are not supported.
   * - :obj:`sklearnex.basic_statistics.BasicStatistics`
     - All parameters are supported
     - Supported data formats:

       - Dense data
       - CSR sparse matrices
     - Sample weights **not** supported for CSR data format
