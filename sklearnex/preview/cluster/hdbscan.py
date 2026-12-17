# ===============================================================================
# Copyright contributors to the oneDAL project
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
# ===============================================================================

# ==============================================================================
# BSD 3-Clause License
#
# Copyright (c) 2007-2026 The scikit-learn developers.
# All rights reserved.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# * Redistributions of source code must retain the above copyright notice, this
#   list of conditions and the following disclaimer.
#
# * Redistributions in binary form must reproduce the above copyright notice,
#   this list of conditions and the following disclaimer in the documentation
#   and/or other materials provided with the distribution.
#
# * Neither the name of the copyright holder nor the names of its
#   contributors may be used to endorse or promote products derived from
#   this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
# ==============================================================================

import numbers
import warnings
from copy import copy

import numpy as np
from sklearn.cluster import HDBSCAN as _sklearn_HDBSCAN
from sklearn.cluster._hdbscan.hdbscan import (
    _OUTLIER_ENCODING,
    remap_single_linkage_tree,
)
from sklearn.utils._array_api import get_namespace_and_device
from sklearn.utils.validation import check_array

from daal4py.sklearn._n_jobs_support import control_n_jobs
from daal4py.sklearn._utils import daal_check_version, is_sparse, sklearn_check_version
from onedal._device_offload import _transfer_to_host

from ..._device_offload import dispatch
from ..._utils import PatchingConditionsChain
from ...base import oneDALEstimator
from ...utils._array_api import base_move_estimator_to, enable_array_api
from ...utils.validation import assert_all_finite, validate_data

if sklearn_check_version("1.9"):
    from sklearn.utils._array_api import move_to

# 'sklearn.cluster._hdbscan._tree.HIERARCHY_dtype', repeated so that a rename in
# that private module breaks only 'dbscan_clustering', not the whole patching
_SINGLE_LINKAGE_TREE_DTYPE = np.dtype(
    [
        ("left_node", np.int64),
        ("right_node", np.int64),
        ("value", np.float64),
        ("cluster_size", np.int64),
    ]
)


def _as_single_linkage_tree(tree):
    """Convert oneDAL's dendrogram table into scikit-learn's record array.

    Parameters
    ----------
    tree : ndarray of shape (n_samples - 1, 4)
        Merges in ascending distance order, as
        ``[left, right, distance, size]``.

    Returns
    -------
    tree : ndarray of shape (n_samples - 1,)
        The same merges, in '_SINGLE_LINKAGE_TREE_DTYPE'.
    """
    # oneDAL returns no table for a single sample, which arrives as a flat array
    tree = np.reshape(tree, (-1, 4))
    result = np.empty(tree.shape[0], dtype=_SINGLE_LINKAGE_TREE_DTYPE)
    result["left_node"] = tree[:, 0]
    result["right_node"] = tree[:, 1]
    result["value"] = tree[:, 2]
    result["cluster_size"] = tree[:, 3]
    return result


# scikit-learn's names of the distances oneDAL computes, as oneDAL names them
_METRIC_ALIASES = {
    "euclidean": "euclidean",
    "l2": "euclidean",
    "manhattan": "manhattan",
    "l1": "manhattan",
    "cityblock": "manhattan",
    "chebyshev": "chebyshev",
    "infinity": "chebyshev",
    "minkowski": "minkowski",
    "p": "minkowski",
    "cosine": "cosine",
}

# the degrees for which the Minkowski distance is one of the dedicated metrics
_MINKOWSKI_DEGREES = {1: "manhattan", 2: "euclidean", np.inf: "chebyshev"}


def _onedal_metric(metric, metric_params, algorithm):
    """Map scikit-learn's distance onto the one oneDAL computes identically.

    Parameters
    ----------
    metric : str or callable
        The ``metric`` parameter of the estimator. Anything that is not a key of
        ``_METRIC_ALIASES``, callables included, gives None.
    metric_params : dict or None
        The ``metric_params`` parameter of the estimator.
    algorithm : str
        The ``algorithm`` parameter of the estimator.

    Returns
    -------
    metric : tuple of (str, float) or None
        oneDAL's metric and Minkowski degree, or None when scikit-learn's result
        or error cannot be reproduced.
    """
    if metric not in _METRIC_ALIASES:
        return None
    # the brute force passes the name to 'pairwise_distances', the trees to
    # 'DistanceMetric', and each of them takes names the other one rejects
    if algorithm == "brute" and metric in ("infinity", "p"):
        return None
    if algorithm in ("kd_tree", "ball_tree") and metric == "cosine":
        return None

    name = _METRIC_ALIASES[metric]
    metric_params = metric_params or {}
    if name != "minkowski":
        return None if metric_params else (name, 2.0)

    if not metric_params:
        # scipy, which serves the brute force, defaults to 'p=2' for 'minkowski',
        # the trees only do for 'p' and raise for 'minkowski'
        if algorithm != "brute" and metric == "minkowski":
            return None
        return "euclidean", 2.0
    if metric_params.keys() != {"p"}:
        return None
    p = metric_params["p"]
    if not isinstance(p, numbers.Real) or not p >= 1:
        return None
    if p in _MINKOWSKI_DEGREES:
        return _MINKOWSKI_DEGREES[p], 2.0
    return "minkowski", float(p)


def _non_finite_rows(X, xp):
    """Classify the samples the way scikit-learn's 'HDBSCAN.fit' does.

    Parameters
    ----------
    X : array of shape (n_samples, n_features)
        The data, in any namespace.
    xp : module
        The namespace of 'X'.

    Returns
    -------
    rows : tuple of three ndarray of int, or None
        None when every value of 'X' is finite. Otherwise the host indices of the
        samples whose sum is finite, infinite and NaN, in that order.
    """
    try:
        assert_all_finite(X)
        return None
    except ValueError:
        pass
    reduced = np.asarray(_transfer_to_host(xp.sum(X, axis=1))[1][0])
    return (
        np.isfinite(reduced).nonzero()[0],
        np.isinf(reduced).nonzero()[0],
        np.isnan(reduced).nonzero()[0],
    )


def _move_indices(indices, xp, device):
    """Move host 'indices' to the namespace 'xp' and to 'device'."""
    # array API is enabled from scikit-learn 1.9, before it the data is NumPy
    if not sklearn_check_version("1.9"):
        return indices
    return move_to(indices, xp=xp, device=device)


__all__ = []

if daal_check_version((2026, "P", 300)):
    from onedal.cluster import HDBSCAN as onedal_HDBSCAN

    @enable_array_api("1.9")
    @control_n_jobs(decorated_methods=["fit"])
    class HDBSCAN(oneDALEstimator, _sklearn_HDBSCAN):
        __doc__ = _sklearn_HDBSCAN.__doc__

        # copied to keep 'control_n_jobs' from modifying scikit-learn's own constraints
        _parameter_constraints: dict = {**_sklearn_HDBSCAN._parameter_constraints}

        _onedal_hdbscan = staticmethod(onedal_HDBSCAN)

        def _onedal_fit(self, X, queue=None):
            # 'copy' has no effect on oneDAL, but scikit-learn's deprecation warning
            # for its default still applies
            if self.copy == "warn":
                warnings.warn(
                    "The default value of `copy` will change from False to True in 1.10."
                    " Explicitly set a value for `copy` to silence this warning.",
                    FutureWarning,
                )

            xp, _, device = get_namespace_and_device(X)
            X = validate_data(
                self,
                X,
                accept_sparse=False,
                dtype=[xp.float64, xp.float32],
                ensure_all_finite=False,
            )
            n_samples = X.shape[0]
            self._metric_params = self.metric_params or {}
            self._min_samples = (
                self.min_cluster_size if self.min_samples is None else self.min_samples
            )

            # as in scikit-learn, the samples with non-finite values are left out of
            # the clustering and labelled after it
            non_finite = _non_finite_rows(X, xp)
            if non_finite is not None:
                finite, infinite, missing = non_finite
                X = xp.take(X, _move_indices(finite, xp, device), axis=0)

            metric, degree = _onedal_metric(
                self.metric, self.metric_params, self.algorithm
            )
            if self.algorithm == "auto":
                # oneDAL computes the cosine distance only in its brute force method
                method = "brute_force" if metric == "cosine" else "kd_tree"
            elif self.algorithm == "brute":
                method = "brute_force"
            else:
                # 'kd_tree' and 'ball_tree' are named the same way in oneDAL
                method = self.algorithm

            onedal_params = {
                "min_cluster_size": self.min_cluster_size,
                "min_samples": self._min_samples,
                "metric": metric,
                "degree": degree,
                "alpha": self.alpha,
                "method": method,
                "leaf_size": self.leaf_size,
                "cluster_selection": self.cluster_selection_method,
                "allow_single_cluster": self.allow_single_cluster,
                "cluster_selection_epsilon": self.cluster_selection_epsilon,
                # oneDAL takes zero as 'no limit on the size of a cluster'
                "max_cluster_size": self.max_cluster_size or 0,
                "store_centers": self.store_centers or "none",
            }
            onedal_estimator = self._onedal_hdbscan(**onedal_params)
            onedal_estimator.fit(X, queue=queue)

            # scikit-learn returns empty centers when no cluster is found; 'empty_like'
            # allocates, so the estimator does not keep a view on 'X'
            if self.store_centers in ("centroid", "both"):
                self.centroids_ = onedal_estimator.centroids_
                if self.centroids_ is None:
                    self.centroids_ = xp.empty_like(X[:0, :])
            if self.store_centers in ("medoid", "both"):
                self.medoids_ = onedal_estimator.medoids_
                if self.medoids_ is None:
                    self.medoids_ = xp.empty_like(X[:0, :])

            labels = onedal_estimator.labels_
            probabilities = onedal_estimator.probabilities_
            tree = _as_single_linkage_tree(onedal_estimator.single_linkage_tree_)

            if non_finite is None:
                self.labels_ = xp.astype(labels, xp.int64)
                self.probabilities_ = probabilities
                self._single_linkage_tree_ = tree
                return

            self._single_linkage_tree_ = remap_single_linkage_tree(
                tree,
                {x: y for x, y in enumerate(finite)},
                non_finite=set(np.hstack([infinite, missing])),
            )

            # outputs are built in the order finite, infinite, missing and put back in
            # place with one 'take': array API does not require index assignment
            order = np.concatenate([finite, infinite, missing])
            position = np.empty_like(order)
            position[order] = np.arange(n_samples)
            position = _move_indices(position, xp, device)

            def full(values, dtype, infinite_value, missing_value):
                parts = [
                    xp.astype(values, dtype),
                    xp.full(len(infinite), infinite_value, dtype=dtype, device=device),
                    xp.full(len(missing), missing_value, dtype=dtype, device=device),
                ]
                return xp.take(xp.concat(parts), position, axis=0)

            # scikit-learn's own dtypes for this case, int32 for the labels
            self.labels_ = full(
                labels,
                xp.int32,
                _OUTLIER_ENCODING["infinite"]["label"],
                _OUTLIER_ENCODING["missing"]["label"],
            )
            self.probabilities_ = full(
                probabilities,
                probabilities.dtype,
                _OUTLIER_ENCODING["infinite"]["prob"],
                _OUTLIER_ENCODING["missing"]["prob"],
            )

        def _onedal_supported(self, method_name, *data):
            class_name = self.__class__.__name__
            patching_status = PatchingConditionsChain(
                f"sklearn.cluster.{class_name}.{method_name}"
            )
            if method_name != "fit":
                raise RuntimeError(
                    f"Unknown method {method_name} in {self.__class__.__name__}"
                )

            # whatever scikit-learn rejects falls back, so that it raises its own error
            X = data[0]
            dal_ready = patching_status.and_conditions(
                [
                    (
                        self.algorithm in ("auto", "brute", "kd_tree", "ball_tree"),
                        f"'{self.algorithm}' algorithm is not supported.",
                    ),
                    (
                        _onedal_metric(self.metric, self.metric_params, self.algorithm)
                        is not None,
                        f"'{self.metric}' metric with metric_params="
                        f"{self.metric_params} and '{self.algorithm}' algorithm is not "
                        "supported. Only the euclidean, manhattan, chebyshev, minkowski "
                        "(p >= 1) and cosine (brute force) distances are supported.",
                    ),
                    (not is_sparse(X), "X is sparse. Sparse input is not supported."),
                ]
            )
            if not dal_ready:
                return patching_status

            # only for the checks below, '_onedal_fit' validates the data
            try:
                xp, _, _ = get_namespace_and_device(X)
                X = check_array(X, dtype="numeric", ensure_all_finite=False)
                non_finite = _non_finite_rows(X, xp)
            except (TypeError, ValueError):
                patching_status.and_conditions(
                    [(False, "X does not pass the validation of scikit-learn.")]
                )
                return patching_status

            n_finite = X.shape[0] if non_finite is None else len(non_finite[0])
            min_samples = (
                self.min_cluster_size if self.min_samples is None else self.min_samples
            )
            patching_status.and_conditions(
                [
                    (n_finite > 1, "X has fewer than two samples with finite values."),
                    (
                        min_samples <= n_finite,
                        "min_samples is larger than the number of samples with finite "
                        "values in X.",
                    ),
                    (
                        # scikit-learn fails on this case before 1.11, see
                        # https://github.com/scikit-learn/scikit-learn/pull/35734
                        non_finite is None
                        or self.store_centers is None
                        or sklearn_check_version("1.11"),
                        "Centers of data with missing values or infinites are not "
                        "supported.",
                    ),
                ]
            )
            return patching_status

        _onedal_cpu_supported = _onedal_supported
        _onedal_gpu_supported = _onedal_supported

        def fit(self, X, y=None):
            self._validate_params()
            dispatch(
                self,
                "fit",
                {
                    "onedal": self.__class__._onedal_fit,
                    "sklearn": _sklearn_HDBSCAN.fit,
                },
                X,
            )

            return self

        fit.__doc__ = _sklearn_HDBSCAN.fit.__doc__

        def dbscan_clustering(self, cut_distance, min_cluster_size=5):
            # 'support_input_format' moves only the arguments, not the fitted 'labels_',
            # so scikit-learn runs on a host copy and returns NumPy like other fallbacks
            host = copy(self)
            host.labels_ = _transfer_to_host(self.labels_)[1][0]
            return super(HDBSCAN, host).dbscan_clustering(cut_distance, min_cluster_size)

        dbscan_clustering.__doc__ = _sklearn_HDBSCAN.dbscan_clustering.__doc__

        def __sklearn_array_api_convert__(self, converter):
            # the record array '_single_linkage_tree_' has no array API form, so it
            # is left out of the conversion and stays on host
            out = base_move_estimator_to(
                self, converter, ["_single_linkage_tree_"], None
            )[0]
            if hasattr(self, "_single_linkage_tree_"):
                out._single_linkage_tree_ = self._single_linkage_tree_
            return out

    __all__ += ["HDBSCAN"]
