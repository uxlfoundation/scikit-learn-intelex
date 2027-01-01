# ==============================================================================
# Copyright 2023 Intel Corporation
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================

import warnings
from abc import ABC

import numpy as np
from sklearn.cluster._kmeans import _kmeans_plusplus
from sklearn.exceptions import ConvergenceWarning
from sklearn.utils import check_random_state

from .._device_offload import supports_queue
from ..basic_statistics import BasicStatistics
from ..common._backend import bind_default_backend
from ..datatypes import from_table, return_type_constructor, to_table
from ..utils import _sycl_queue_manager as QM
from ..utils.validation import _is_arraylike_not_scalar, _is_csr
from .kmeans_init import KMeansInit


class KMeans(ABC):
    def __init__(
        self,
        n_clusters=8,
        *,
        init="k-means++",
        n_init="auto",
        max_iter=300,
        tol=1e-4,
        verbose=0,
        random_state=None,
        algorithm="lloyd",
    ):
        self.n_clusters = n_clusters
        self.init = init
        self.n_init = n_init
        self.max_iter = max_iter
        self.tol = tol
        self.verbose = verbose
        self.random_state = random_state
        self.algorithm = algorithm

    @bind_default_backend("kmeans_common", no_policy=True)
    def _is_same_clustering(self, labels, best_labels, n_clusters): ...

    @bind_default_backend("kmeans.clustering")
    def train(self, params, X_table, centroids_table): ...

    @bind_default_backend("kmeans.clustering")
    def infer(self, params, model, X_table): ...

    @bind_default_backend("kmeans.clustering")
    def model(self): ...

    def _get_basic_statistics_backend(self, result_options):
        return BasicStatistics(result_options)

    def _tolerance(self, X_table, rtol, is_csr, dtype):
        if rtol == 0.0:
            return 0.0
        dummy = to_table(None)
        bs = self._get_basic_statistics_backend("variance")
        res = bs._compute_raw(X_table, dummy, dtype, is_csr)
        mean_var = from_table(res.variance).mean()
        return mean_var * rtol

    def _compute_tolerance(self, X_table, is_csr, dtype):
        """Compute absolute tolerance from relative tolerance using data variance."""
        self._tol = self._tolerance(X_table, self.tol, is_csr, dtype)

    def _is_far_from_origin(self, offset, spread, dtype):
        """Check if dense data has to be shifted to get accurate distances.

        oneDAL computes distances as ``||x||^2 - 2 x.c + ||c||^2``, so their
        rounding error grows with the squared offset of the data, while the
        distances themselves only depend on its squared spread.
        """
        return np.finfo(dtype).eps * np.square(offset).sum() > 1e-5 * spread

    def _subtract_offset(self, X, offset_table):
        return to_table(X - from_table(offset_table, like=X), queue=QM.get_global_queue())

    def _get_onedal_params(self, is_csr=False, dtype=np.float32, result_options=None):
        thr = self._tol if hasattr(self, "_tol") else self.tol
        return {
            # fptype chosen from input table dtype (pattern)
            "fptype": dtype,
            # map method names to backend dispatch (CSR vs dense)
            "method": "lloyd_csr" if is_csr else "by_default",
            "seed": -1,
            "max_iteration_count": self.max_iter,
            "cluster_count": self.n_clusters,
            "accuracy_threshold": thr,
            "result_options": "" if result_options is None else result_options,
        }

    def _get_kmeans_init(self, cluster_count, seed, algorithm, is_csr):
        return KMeansInit(
            cluster_count=cluster_count,
            seed=seed,
            algorithm=algorithm,
            is_csr=is_csr,
        )

    def _init_centroids_onedal(
        self,
        X_table,
        init,
        random_seed,
        is_csr,
        dtype=np.float32,
        n_centroids=None,
    ):
        n_clusters = self.n_clusters if n_centroids is None else n_centroids

        if isinstance(init, str) and init == "k-means++":
            algorithm = "plus_plus_dense" if not is_csr else "plus_plus_csr"
        elif isinstance(init, str) and init == "random":
            algorithm = "random_dense" if not is_csr else "random_csr"
        elif _is_arraylike_not_scalar(init):
            if _is_csr(init):
                init = init.toarray()
            return to_table(init, queue=QM.get_global_queue())
        else:
            raise ValueError(
                "init should be either 'k-means++', 'random', a ndarray "
                f"or a callable, got '{init}' instead."
            )

        alg = self._get_kmeans_init(
            cluster_count=n_clusters,
            seed=random_seed,
            algorithm=algorithm,
            is_csr=is_csr,
        )
        centers = alg.compute_raw(X_table, dtype, queue=QM.get_global_queue())
        return centers

    def _init_centroids_sklearn(self, X, init, random_state, dtype=np.float32):
        n_samples = X.shape[0]
        if isinstance(init, str) and init == "k-means++":
            centers, _ = _kmeans_plusplus(X, self.n_clusters, random_state=random_state)
        elif isinstance(init, str) and init == "random":
            seeds = random_state.choice(n_samples, size=self.n_clusters, replace=False)
            centers = X[seeds]
        elif callable(init):
            cc_arr = init(X, self.n_clusters, random_state)
            cc_arr = np.ascontiguousarray(cc_arr, dtype=dtype)
            # Validate callable return shape (original logic restored)
            if cc_arr.shape[0] != self.n_clusters:
                raise ValueError(
                    f"The shape of the initial centers {cc_arr.shape} does not "
                    f"match the number of clusters {self.n_clusters}."
                )
            if cc_arr.shape[1] != X.shape[1]:
                raise ValueError(
                    f"The shape of the initial centers {cc_arr.shape} does not "
                    f"match the number of features of the data {X.shape[1]}."
                )
            centers = cc_arr
        elif _is_arraylike_not_scalar(init):
            centers = init
        else:
            raise ValueError(
                f"init should be either 'k-means++', 'random', a ndarray or a "
                f"callable, got '{init}' instead."
            )

        return to_table(centers, queue=getattr(QM.get_global_queue(), "_queue", None))

    def _fit_backend(self, X_table, centroids_table, dtype=np.float32, is_csr=False):
        params = self._get_onedal_params(is_csr, dtype)
        result = self.train(params, X_table, centroids_table)
        return (
            result.responses,
            result.objective_function_value,
            result.model,
            result.iteration_count,
        )

    def _predict_backend(self, X, X_table, result_options=None):
        is_csr, dtype, model = _is_csr(X), X_table.dtype, self.model_

        if not is_csr:
            centers = from_table(model.centroids)
            offset = centers.mean(axis=0, keepdims=True, dtype=np.float64).astype(dtype)
            centers = centers - offset
            spread = np.square(centers).sum(axis=1).mean()
            if self._is_far_from_origin(offset, spread, dtype):
                queue = QM.get_global_queue()
                X_table = self._subtract_offset(X, to_table(offset, queue=queue))
                model = self.model()
                model.centroids = to_table(centers, queue=queue)

        params = self._get_onedal_params(is_csr, dtype, result_options)
        return self.infer(params, model, X_table)

    @supports_queue
    def fit(self, X, y=None, queue=None):
        is_csr = _is_csr(X)
        X_table = to_table(X, queue=queue)
        dtype = X_table.dtype
        self._input_type = return_type_constructor(X)  # lightweight callable

        offset_table = None
        if not is_csr:
            bs = self._get_basic_statistics_backend("mean|variance")
            res = bs._compute_raw(X_table, to_table(None), dtype, is_csr)
            mean, variance = from_table(res.mean, res.variance)
            if self._is_far_from_origin(mean, variance.sum(), dtype):
                offset_table = res.mean
                X_table = self._subtract_offset(X, offset_table)

        self._compute_tolerance(X_table, is_csr, dtype)
        self.n_features_in_ = X_table.column_count

        best_model, best_n_iter = None, None
        best_inertia, best_labels = None, None

        def is_better_iteration(inertia, labels):
            if best_inertia is None:
                return True
            else:
                better_inertia = inertia < best_inertia
                return better_inertia and not self._is_same_clustering(
                    labels, best_labels, self.n_clusters
                )

        random_state = check_random_state(self.random_state)

        init = self.init
        use_onedal_init = not callable(self.init)

        # Resolve n_init from 'auto' to integer if not already resolved
        # by the sklearnex layer (_resolve_n_init).
        n_init = self.n_init
        if isinstance(n_init, str) and n_init == "auto":
            default_n_init = 10
            if isinstance(init, str) and init == "k-means++":
                n_init = 1
            elif isinstance(init, str) and init == "random":
                n_init = default_n_init
            elif callable(init):
                n_init = default_n_init
            else:  # array-like
                n_init = 1

        if _is_arraylike_not_scalar(init) and n_init != 1:
            warnings.warn(
                (
                    "Explicit initial center position passed: performing only "
                    f"one init in {self.__class__.__name__} instead of "
                    f"n_init={n_init}."
                ),
                RuntimeWarning,
                stacklevel=2,
            )
            n_init = 1

        for init_idx in range(n_init):
            if use_onedal_init:
                seed = random_state.randint(np.iinfo("i").max)
                centroids_table = self._init_centroids_onedal(
                    X_table, init, seed, is_csr, dtype=dtype
                )
            else:
                centroids_table = self._init_centroids_sklearn(
                    X, init, random_state, dtype=dtype
                )

            # k-means++ and random already select from the shifted data
            if offset_table is not None and not isinstance(init, str):
                centroids_table = self._subtract_offset(
                    from_table(centroids_table, like=X), offset_table
                )

            if self.verbose:
                print("Initialization complete")

            labels, inertia, model, n_iter = self._fit_backend(
                X_table, centroids_table, dtype, is_csr
            )

            if self.verbose:
                print("Iteration {}, inertia {}.".format(n_iter, inertia))

            if is_better_iteration(inertia, labels):
                best_model, best_n_iter = model, n_iter
                best_inertia, best_labels = inertia, labels

        # assign learned attributes (pattern)
        self.model_ = best_model
        self.n_iter_ = best_n_iter
        self.inertia_ = best_inertia
        self.labels_ = from_table(best_labels, like=X)[:, 0]

        if offset_table is not None:
            centers, offset = from_table(best_model.centroids, offset_table, like=X)
            self.model_.centroids = to_table(centers + offset, queue=queue)
        return self

    @property
    def cluster_centers_(self):
        if not hasattr(self, "_cluster_centers_") or self._cluster_centers_ is None:
            if not hasattr(self, "model_"):
                raise NameError("This model has not been trained")
            self._cluster_centers_ = from_table(
                self.model_.centroids,
                like=getattr(self, "_input_type", None),
            )
        return self._cluster_centers_

    @cluster_centers_.setter
    def cluster_centers_(self, cluster_centers):
        self._cluster_centers_ = cluster_centers
        self.n_iter_ = 0
        self.inertia_ = 0
        # keep backend model in sync when model exists
        if self.model_ is not None:
            self.model_.centroids = to_table(self._cluster_centers_)
            self.n_features_in_ = self.model_.centroids.column_count
            self.labels_ = np.arange(self.model_.centroids.row_count)

    @cluster_centers_.deleter
    def cluster_centers_(self):
        self._cluster_centers_ = None

    def _create_model(self, cluster_centers, labels) -> None:
        self.model_ = self.model()
        self._cluster_centers_ = cluster_centers
        self.model_.centroids = to_table(self._cluster_centers_)
        self.n_features_in_ = self.model_.centroids.column_count
        self.labels_ = labels

    @supports_queue
    def predict(self, X, queue=None):
        X_table = to_table(X, queue=queue)
        result = self._predict_backend(X, X_table)
        return from_table(result.responses, like=X)[:, 0]

    @supports_queue
    def score(self, X, queue=None):
        X_table = to_table(X, queue=queue)
        result = self._predict_backend(
            X, X_table, result_options="compute_exact_objective_function"
        )
        return -1 * result.objective_function_value
