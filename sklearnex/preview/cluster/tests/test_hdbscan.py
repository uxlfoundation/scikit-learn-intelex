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

import array_api_strict
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy import sparse as sp
from sklearn.cluster import HDBSCAN as _sklearn_HDBSCAN
from sklearn.metrics import adjusted_rand_score, pairwise_distances

from daal4py.sklearn._utils import (
    _package_check_version,
    daal_check_version,
    sklearn_check_version,
)
from onedal.tests.utils._dataframes_support import (
    _as_numpy,
    _convert_to_dataframe,
    dpnp_available,
    dpnp_to_strict_working,
    get_dataframes_and_queues,
    torch_available,
    torch_xpu_available,
)
from onedal.tests.utils._device_selection import is_sycl_device_available

if sklearn_check_version("1.9"):
    from sklearn.utils._array_api import (
        get_namespace_and_device,
        move_estimator_to,
        move_to,
    )

    from sklearnex.tests.utils.misc import assert_same_namespace

if dpnp_available:
    import dpnp
if torch_available:
    import torch

pytestmark = pytest.mark.skipif(
    not daal_check_version((2026, "P", 300)),
    reason="HDBSCAN requires oneDAL >= 2026.3",
)

_csr_array = sp.csr_array if hasattr(sp, "csr_array") else sp.csr_matrix

# Three tight groups, far apart and in different directions from the origin, so
# that every supported metric, cosine included, has to recover exactly them.
_GROUP_SIZE = 15
_CENTERS = np.array([[20.0, 1.0], [1.0, 20.0], [-20.0, -20.0]])
_MIN_CLUSTER_SIZE = 5


def _grouped_data(dtype=np.float64):
    generator = np.random.default_rng(42)
    X = np.concatenate(
        [
            center + generator.normal(scale=0.05, size=(_GROUP_SIZE, len(center)))
            for center in _CENTERS
        ]
    )
    return X.astype(dtype)


def _groups(X):
    """The samples of every group, in the order the data was built in."""
    return [X[i * _GROUP_SIZE : (i + 1) * _GROUP_SIZE] for i in range(len(_CENTERS))]


def assert_groups_found(labels):
    """Check that a clustering is exactly the grouping the data was built from.

    The clusters are the same as scikit-learn's, but the two implementations do
    not necessarily number them in the same way, so a clustering is compared
    through the grouping of the samples that it induces rather than by label.
    """
    labels = _as_numpy(labels)
    found = [set(group.tolist()) for group in _groups(labels)]
    assert all(len(group) == 1 for group in found), f"groups not recovered: {labels}"
    # every group is a cluster of its own, and nothing was labelled as noise
    assert len(set().union(*found)) == len(_CENTERS)
    assert -1 not in set().union(*found)


def _fit_both(X, X_sklearn=None, **params):
    """Fit scikit-learn's estimator and the patched one, each on its own copy.

    Returns
    -------
    expected, result : HDBSCAN or Exception
        The fitted estimators, or what each of them raised.
    """
    from sklearnex.preview.cluster import HDBSCAN

    params.setdefault("copy", False)
    outcomes = []
    for estimator, data in (
        (_sklearn_HDBSCAN, X if X_sklearn is None else X_sklearn),
        (HDBSCAN, X),
    ):
        try:
            outcomes.append(estimator(**params).fit(data))
        except Exception as error:
            outcomes.append(error)
    return outcomes


def _assert_same_error(expected, result):
    assert isinstance(expected, Exception), "scikit-learn did not raise"
    assert type(result) is type(expected)
    assert str(result) == str(expected)


def _assert_same_partition(expected, result):
    """The same clustering, with the same special labels, in any numbering."""
    expected, result = _as_numpy(expected), _as_numpy(result)
    assert expected.shape == result.shape
    for special in (-1, -2, -3):
        assert_array_equal(expected == special, result == special)
    pairs = set(zip(expected.tolist(), result.tolist()))
    assert len(pairs) == len(set(expected.tolist())) == len(set(result.tolist()))


# 'probabilities_' against scikit-learn's, which computes them in float64
_ATOL_PROBABILITIES = {np.float32: 1e-5, np.float64: 1e-8}

# Before 2026.4 oneDAL's brute force left the squared Euclidean distances as norms
# minus a dot product, which loses digits on small distances far from the origin.
_BRUTE_FORCE_IS_PRECISE = daal_check_version((2026, "P", 400))

# Tied merges are not necessarily taken in scikit-learn's order, which can move a
# few samples between a cluster and the noise on data without clear groups.
_MIN_ARI = 0.9


@pytest.mark.parametrize("dataframe,queue", get_dataframes_and_queues())
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_sklearnex_import_hdbscan(dataframe, queue, dtype):
    """oneDAL must find the groups the data was built from, as scikit-learn does."""
    X = _grouped_data(dtype)
    X_df = _convert_to_dataframe(X, sycl_queue=queue, target_df=dataframe)

    expected, result = _fit_both(
        X_df, X, min_cluster_size=_MIN_CLUSTER_SIZE, store_centers="both"
    )
    assert "sklearnex" in result.__module__
    assert_groups_found(result.labels_)
    _assert_same_partition(expected.labels_, result.labels_)

    # the floating-point outputs follow the data, the others are scikit-learn's
    assert _as_numpy(result.labels_).dtype == expected.labels_.dtype
    assert result._single_linkage_tree_.dtype == expected._single_linkage_tree_.dtype
    for attribute in ("probabilities_", "centroids_", "medoids_"):
        assert _as_numpy(getattr(result, attribute)).dtype == dtype
    assert result._min_samples == expected._min_samples
    assert result._metric_params == expected._metric_params

    assert_allclose(
        _as_numpy(result.probabilities_),
        expected.probabilities_,
        atol=_ATOL_PROBABILITIES[dtype],
    )


def test_hdbscan_centers_all_noise():
    """No cluster means no center, reported as scikit-learn reports it."""
    from sklearnex.preview.cluster import HDBSCAN

    X = _grouped_data()
    # a cluster has to hold every sample to be kept, which none of the groups does
    hdbscan = HDBSCAN(min_cluster_size=len(X), store_centers="both").fit(X)
    assert (_as_numpy(hdbscan.labels_) == -1).all()

    # oneDAL reports no centers at all here, while scikit-learn returns them empty
    for centers in (hdbscan.centroids_, hdbscan.medoids_):
        assert _as_numpy(centers).shape == (0, X.shape[1])
        # not a view on 'X', which would keep the whole input alive
        assert centers.base is None


@pytest.mark.parametrize("dataframe,queue", get_dataframes_and_queues())
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_hdbscan_probabilities(dataframe, queue, dtype):
    """'probabilities_' must be a membership strength in the assigned cluster."""
    from sklearnex.preview.cluster import HDBSCAN

    X_df = _convert_to_dataframe(
        _grouped_data(dtype), sycl_queue=queue, target_df=dataframe
    )
    hdbscan = HDBSCAN(min_cluster_size=_MIN_CLUSTER_SIZE).fit(X_df)

    labels = _as_numpy(hdbscan.labels_)
    probabilities = _as_numpy(hdbscan.probabilities_)
    assert probabilities.shape == labels.shape
    assert np.all(probabilities >= 0) and np.all(probabilities <= 1)

    # a sample belongs to its cluster to some degree, noise to none at all
    assert np.all(probabilities[labels == -1] == 0)
    assert np.all(probabilities[labels != -1] > 0)

    # the strengths are relative to the most persistent member of the cluster,
    # which therefore reaches 1
    for label in np.unique(labels[labels != -1]):
        assert_allclose(probabilities[labels == label].max(), 1.0)


@pytest.mark.skipif(
    not sklearn_check_version("1.9"),
    reason="array API support of HDBSCAN needs scikit-learn 1.9",
)
@pytest.mark.parametrize("dataframe,queue", get_dataframes_and_queues())
@pytest.mark.parametrize(
    "metric",
    [
        "euclidean",
        # scikit-learn computes this metric, oneDAL does not
        pytest.param("braycurtis", marks=pytest.mark.allow_sklearn_fallback),
    ],
)
def test_hdbscan_dbscan_clustering(dataframe, queue, metric, with_array_api):
    """The dendrogram is cut as scikit-learn cuts it, fitted by oneDAL or not.

    This is the point of exporting it: the DBSCAN clustering at a given epsilon
    comes out of the hierarchy that was already built, without fitting again.
    """
    X = _grouped_data()
    X_df = _convert_to_dataframe(X, sycl_queue=queue, target_df=dataframe)
    # below every merge, between the groups and above every merge, in both metrics
    cut_distances = (1e-6, 0.5, 1000.0)

    expected, result = _fit_both(
        X_df, X, min_cluster_size=_MIN_CLUSTER_SIZE, metric=metric
    )
    cuts = [result.dbscan_clustering(distance) for distance in cut_distances]

    for distance, cut in zip(cut_distances, cuts):
        # scikit-learn computes the cut, so it comes back as NumPy for any input
        assert isinstance(cut, np.ndarray)
        _assert_same_partition(expected.dbscan_clustering(distance), cut)
    assert np.all(cuts[0] == -1)
    assert_groups_found(cuts[1])
    assert len(np.unique(cuts[2])) == 1


@pytest.mark.allow_sklearn_fallback
def test_hdbscan_sparse_falls_back():
    """Sparse data is clustered by scikit-learn, which supports it."""
    from sklearnex.preview.cluster import HDBSCAN

    hdbscan = HDBSCAN(min_cluster_size=_MIN_CLUSTER_SIZE).fit(_csr_array(_grouped_data()))
    assert_groups_found(hdbscan.labels_)


@pytest.fixture
def non_finite_data(dtype):
    """The grouped data in the 'dtype' of the test, with NaN and inf in five samples."""
    X = _grouped_data(dtype)
    X[3, 0] = np.nan
    X[17, 1] = np.inf
    X[20, 0] = -np.inf
    X[33] = [np.nan, np.inf]
    # infinities of both signs sum to NaN, which scikit-learn takes as missing
    X[40] = [np.inf, -np.inf]
    return X


@pytest.mark.parametrize("dataframe,queue", get_dataframes_and_queues())
@pytest.mark.parametrize("algorithm", ["auto", "brute", "kd_tree"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_hdbscan_non_finite_matches_sklearn(
    dataframe, queue, algorithm, dtype, non_finite_data
):
    """The samples with NaN or inf are labelled as scikit-learn labels them."""
    X = non_finite_data
    X_df = _convert_to_dataframe(X, sycl_queue=queue, target_df=dataframe)
    expected, result = _fit_both(
        X_df, X, min_cluster_size=_MIN_CLUSTER_SIZE, algorithm=algorithm
    )

    labels = _as_numpy(result.labels_)
    assert labels.dtype == expected.labels_.dtype
    assert_array_equal(labels[[17, 20]], -2)
    assert_array_equal(labels[[3, 33, 40]], -3)
    _assert_same_partition(expected.labels_, labels)

    probabilities = _as_numpy(result.probabilities_)
    assert probabilities.dtype == dtype
    assert_array_equal(np.isnan(probabilities), np.isnan(expected.probabilities_))
    imprecise = (
        algorithm == "brute" and dtype == np.float32 and not _BRUTE_FORCE_IS_PRECISE
    )
    assert_allclose(
        probabilities,
        expected.probabilities_,
        atol=0.1 if imprecise else _ATOL_PROBABILITIES[dtype],
    )

    tree = result._single_linkage_tree_
    assert tree.dtype == expected._single_linkage_tree_.dtype
    assert tree.shape == expected._single_linkage_tree_.shape
    # the outliers are merged last, at an infinite distance, in scikit-learn's order
    n_outliers = 5
    assert_array_equal(tree[-n_outliers:], expected._single_linkage_tree_[-n_outliers:])
    assert np.all(np.isfinite(tree["value"][:-n_outliers]))

    for cut_distance in (5.0, 1000.0):
        _assert_same_partition(
            expected.dbscan_clustering(cut_distance),
            result.dbscan_clustering(cut_distance),
        )


@pytest.mark.parametrize("dataframe,queue", get_dataframes_and_queues())
@pytest.mark.parametrize("algorithm", ["brute", "kd_tree"])
@pytest.mark.parametrize("non_finite", [False, True])
def test_hdbscan_overflowing_row_sum(dataframe, queue, algorithm, non_finite):
    """A sample is finite by its values, not by its sum, which can overflow.

    With a NaN elsewhere scikit-learn classifies the rows by their sums, so the
    overflowing sample is then labelled as infinite, as scikit-learn labels it.
    """
    X = _grouped_data()
    X[0] = np.finfo(np.float64).max / 1.5
    if non_finite:
        X[1, 0] = np.nan
    X_df = _convert_to_dataframe(X, sycl_queue=queue, target_df=dataframe)
    # the Chebyshev distance to the large sample stays finite
    expected, result = _fit_both(
        X_df,
        X,
        min_cluster_size=_MIN_CLUSTER_SIZE,
        metric="chebyshev",
        algorithm=algorithm,
    )
    labels = _as_numpy(result.labels_)
    assert labels[0] == (-2 if non_finite else -1)
    _assert_same_partition(expected.labels_, labels)


def _hierarchy_data(dtype=np.float64):
    """Groups of different sizes and spreads, and scattered noise around them.

    Unlike '_grouped_data', its merge distances spread over a wide range, so that
    every parameter of the cluster selection has merges to act on.
    """
    generator = np.random.default_rng(0)
    groups = [
        ((0, 0, 0), 0.3, 60),
        ((3, 0, 1), 0.6, 60),
        ((0, 4, -1), 1.0, 60),
        ((4, 4, 4), 0.4, 40),
    ]
    X = np.concatenate(
        [generator.normal(center, scale, size=(n, 3)) for center, scale, n in groups]
        + [generator.uniform(-3, 7, size=(20, 3))]
    )
    return X.astype(dtype)


# The merge distances of two oneDAL fits computed with the same arithmetic. The
# float64 bound leaves room for the order of the reductions.
_RTOL = {np.float32: 5e-6, np.float64: 1e-10}
_RTOL_BRUTE = _RTOL if _BRUTE_FORCE_IS_PRECISE else {np.float32: 2e-3, np.float64: 1e-10}


def _partitions(tree, cuts):
    """The connected components of a dendrogram below each of the cut distances.

    Unlike the rows of the dendrogram, which order tied merges arbitrarily, these
    are the same for any two dendrograms of the same hierarchy.
    """
    n_samples = len(tree) + 1
    members = {i: [i] for i in range(n_samples)}
    component = np.arange(n_samples)
    partitions, row = [], 0
    for cut in cuts:
        while row < len(tree) and tree["value"][row] < cut:
            node = n_samples + row
            members[node] = members.pop(tree["left_node"][row]) + members.pop(
                tree["right_node"][row]
            )
            component[members[node]] = node
            row += 1
        # numbered by first sample, so that equal partitions compare equal
        _, first, inverse = np.unique(component, return_index=True, return_inverse=True)
        partitions.append(np.argsort(np.argsort(first))[inverse])
    return partitions


def _assert_same_hierarchy(expected, result, rtol, atol=0.0):
    """Two dendrograms with the same merge distances and the same partitions.

    The partitions are compared halfway between consecutive merge distances that
    are further apart than the tolerance, so a rounding error cannot move a merge
    across a cut.
    """
    distances = np.sort(expected["value"])
    assert_allclose(np.sort(result["value"]), distances, rtol=rtol, atol=atol)
    gaps = np.flatnonzero(np.diff(distances) > 4 * (rtol * distances[1:] + atol))
    cuts = (distances[gaps] + distances[gaps + 1]) / 2
    for expected_partition, partition in zip(
        _partitions(expected, cuts), _partitions(result, cuts)
    ):
        assert_array_equal(partition, expected_partition)


def _same_partition(expected, result):
    try:
        _assert_same_partition(expected, result)
    except AssertionError:
        return False
    return True


@pytest.mark.parametrize("dataframe,queue", get_dataframes_and_queues())
@pytest.mark.parametrize(
    "cluster_selection_method,params,changes",
    [
        ("eom", {"max_cluster_size": 50}, True),
        # scikit-learn applies 'max_cluster_size' to the excess of mass only
        ("leaf", {"max_cluster_size": 50}, False),
        ("eom", {"cluster_selection_epsilon": 1.5}, True),
        ("eom", {"cluster_selection_epsilon": 2.0}, True),
        ("leaf", {"cluster_selection_epsilon": 0.5}, True),
        ("leaf", {"cluster_selection_epsilon": 2.0}, True),
    ],
)
def test_hdbscan_cluster_selection_parameters(
    dataframe, queue, cluster_selection_method, params, changes
):
    """'max_cluster_size' and 'cluster_selection_epsilon' act as scikit-learn documents.

    scikit-learn itself fails on most values of 'cluster_selection_epsilon' that have
    an effect (scikit-learn/scikit-learn#33219), so there is no result to compare
    with and what the parameter guarantees is checked instead.
    """
    from sklearnex.preview.cluster import HDBSCAN

    X_df = _convert_to_dataframe(_hierarchy_data(), sycl_queue=queue, target_df=dataframe)
    hdbscan = HDBSCAN(cluster_selection_method=cluster_selection_method, **params)
    hdbscan.fit(X_df)
    default = HDBSCAN(cluster_selection_method=cluster_selection_method).fit(X_df)

    labels, default_labels = _as_numpy(hdbscan.labels_), _as_numpy(default.labels_)
    assert _same_partition(default_labels, labels) != changes

    epsilon = params.get("cluster_selection_epsilon", 0.0)
    if epsilon:
        # the samples connected below epsilon are never split between clusters
        (component,) = _partitions(hdbscan._single_linkage_tree_, [epsilon])
        for samples in (component == c for c in np.unique(component)):
            assert len(np.unique(labels[samples & (labels != -1)])) <= 1

        # epsilon only merges clusters, so the clusters without it are not split
        # either and their samples stay in a cluster
        for cluster in np.unique(default_labels[default_labels != -1]):
            merged = labels[default_labels == cluster]
            assert np.all(merged != -1)
            assert len(np.unique(merged)) == 1


def _assert_tree_structure(tree):
    """A binary dendrogram in scikit-learn's layout, whatever the order of ties."""
    n_samples = len(tree) + 1
    # infinite for the non-finite samples, merged last
    assert np.all(tree["value"][1:] >= tree["value"][:-1])

    # row 'i' creates the node 'n_samples + i' out of two earlier nodes, and every
    # node but the root is merged exactly once
    children = np.concatenate([tree["left_node"], tree["right_node"]])
    rows = np.concatenate([np.arange(len(tree))] * 2)
    assert np.all(children < n_samples + rows)
    assert_array_equal(np.sort(children), np.arange(2 * n_samples - 2))

    sizes = np.concatenate([np.ones(n_samples, dtype=np.int64), tree["cluster_size"]])
    assert_array_equal(
        tree["cluster_size"], sizes[tree["left_node"]] + sizes[tree["right_node"]]
    )
    assert tree["cluster_size"][-1] == n_samples


@pytest.mark.parametrize("dataframe,queue", get_dataframes_and_queues())
@pytest.mark.parametrize("algorithm", ["brute", "kd_tree", "ball_tree"])
@pytest.mark.parametrize("min_samples", [1, None, 20])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_hdbscan_single_linkage_tree_structure(
    dataframe, queue, algorithm, min_samples, dtype
):
    """'_single_linkage_tree_' must be a well-formed dendrogram of all the samples."""
    from sklearnex.preview.cluster import HDBSCAN

    X = _hierarchy_data(dtype)
    X_df = _convert_to_dataframe(X, sycl_queue=queue, target_df=dataframe)
    hdbscan = HDBSCAN(algorithm=algorithm, min_samples=min_samples).fit(X_df)

    tree = hdbscan._single_linkage_tree_
    assert tree.shape == (len(X) - 1,)
    _assert_tree_structure(tree)
    # every merge distance is a mutual reachability distance, so at least the core
    # distance of a sample, which is positive for these distinct samples unless
    # 'min_samples' counts only the sample itself
    assert np.all(np.isfinite(tree["value"]))
    assert np.all(tree["value"] > 0)


# The cosine distance is one minus a dot product, rounded to the absolute precision
# of float32 however small the distance.
_ATOL_COSINE = 1e-6

_TREES = ("kd_tree", "ball_tree")
_ALGORITHMS = ("auto", "brute") + _TREES


def _metric_cases(*metrics):
    """One (metric, metric_params, algorithm) case per algorithm of every metric."""
    return [
        (metric, metric_params, algorithm)
        for metric, metric_params, algorithms in metrics
        for algorithm in algorithms
    ]


# what oneDAL computes: scikit-learn's brute force and its trees each take metric
# names and defaults that the other one rejects
_OFFLOADED_CASES = [
    case + ({},)
    for case in _metric_cases(
        ("euclidean", None, _ALGORITHMS),
        ("euclidean", {}, _ALGORITHMS),
        ("l2", None, _ALGORITHMS),
        ("manhattan", None, _ALGORITHMS),
        ("l1", None, _ALGORITHMS),
        ("cityblock", None, _ALGORITHMS),
        ("chebyshev", None, _ALGORITHMS),
        ("infinity", None, ("auto",) + _TREES),
        ("p", None, ("auto",) + _TREES),
        ("p", {"p": 3}, ("auto",) + _TREES),
        ("minkowski", None, ("brute",)),
        ("minkowski", {"p": 1}, _ALGORITHMS),
        ("minkowski", {"p": 2.0}, _ALGORITHMS),
        ("minkowski", {"p": np.inf}, _ALGORITHMS),
        ("minkowski", {"p": 1.5}, _ALGORITHMS),
        ("cosine", None, ("auto", "brute")),
    )
] + [
    # scikit-learn's brute force scales the core distances by 'alpha' too, its
    # trees do not
    ("euclidean", None, "brute", {"alpha": 0.5}),
    ("euclidean", None, "kd_tree", {"alpha": 2.0}),
    # 'leaf_size' changes how the neighbors are searched, never the hierarchy
    ("euclidean", None, "kd_tree", {"leaf_size": 1}),
    ("manhattan", None, "ball_tree", {"leaf_size": 1000}),
]

# what scikit-learn computes and oneDAL does not, and what scikit-learn rejects
_FALLBACK_CASES = _metric_cases(
    ("infinity", None, ("brute",)),
    ("p", None, ("brute",)),
    ("p", {"p": 3}, ("brute",)),
    ("minkowski", None, ("auto",) + _TREES),
    ("minkowski", {"p": 0.5}, _ALGORITHMS),
    ("minkowski", {"p": 2, "w": np.ones(2)}, _ALGORITHMS),
    ("euclidean", {"p": 2}, _ALGORITHMS),
    ("cosine", None, _TREES),
    ("seuclidean", None, _ALGORITHMS),
)


@pytest.mark.parametrize("metric,metric_params,algorithm,params", _OFFLOADED_CASES)
@pytest.mark.parametrize("min_samples", [1, None, 20])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_hdbscan_matches_sklearn(
    metric, metric_params, algorithm, params, min_samples, dtype
):
    """The clusters, the merge distances and the partitions between are scikit-learn's.

    Only the order of tied merges, and so the rows of the dendrogram, may differ.
    """
    expected, result = _fit_both(
        _hierarchy_data(dtype),
        metric=metric,
        metric_params=metric_params,
        algorithm=algorithm,
        min_samples=min_samples,
        **params,
    )
    assert adjusted_rand_score(expected.labels_, result.labels_) > _MIN_ARI
    _assert_same_hierarchy(
        expected._single_linkage_tree_,
        result._single_linkage_tree_,
        (_RTOL_BRUTE if algorithm == "brute" else _RTOL)[dtype],
        _ATOL_COSINE if metric == "cosine" and dtype == np.float32 else 0.0,
    )


@pytest.mark.allow_sklearn_fallback
@pytest.mark.parametrize("metric,metric_params,algorithm", _FALLBACK_CASES)
def test_hdbscan_metric_fallback_matches_sklearn(metric, metric_params, algorithm):
    """A metric oneDAL does not compute gives scikit-learn's clusters or its error."""
    expected, result = _fit_both(
        _grouped_data(),
        min_cluster_size=_MIN_CLUSTER_SIZE,
        metric=metric,
        metric_params=metric_params,
        algorithm=algorithm,
    )
    if isinstance(expected, Exception):
        _assert_same_error(expected, result)
    else:
        _assert_same_partition(expected.labels_, result.labels_)


@pytest.mark.parametrize("dataframe,queue", get_dataframes_and_queues())
@pytest.mark.parametrize("cluster_selection_method", ["eom", "leaf"])
@pytest.mark.parametrize("allow_single_cluster", [False, True])
@pytest.mark.parametrize("max_cluster_size", [None, 50])
@pytest.mark.parametrize("min_cluster_size,min_samples", [(5, None), (5, 1), (15, 3)])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_hdbscan_selection_matches_sklearn(
    dataframe,
    queue,
    cluster_selection_method,
    allow_single_cluster,
    max_cluster_size,
    min_cluster_size,
    min_samples,
    dtype,
):
    """The clusters selected from the hierarchy are the ones scikit-learn selects."""
    X = _hierarchy_data(dtype)
    X_df = _convert_to_dataframe(X, sycl_queue=queue, target_df=dataframe)
    expected, result = _fit_both(
        X_df,
        X,
        min_cluster_size=min_cluster_size,
        min_samples=min_samples,
        cluster_selection_method=cluster_selection_method,
        allow_single_cluster=allow_single_cluster,
        max_cluster_size=max_cluster_size,
    )
    labels = _as_numpy(result.labels_)
    assert adjusted_rand_score(expected.labels_, labels) > _MIN_ARI


@pytest.mark.parametrize("algorithm", ["brute", "kd_tree"])
@pytest.mark.parametrize("min_samples", [1, 2, 3, 5])
def test_hdbscan_duplicates(algorithm, min_samples):
    """Repeated samples merge at distance zero, then as scikit-learn merges them."""
    X = np.repeat(_hierarchy_data()[::4], 3, axis=0)
    expected, result = _fit_both(X, algorithm=algorithm, min_samples=min_samples)

    tree = result._single_linkage_tree_
    _assert_tree_structure(tree)
    # brute force expands the squared distance into norms and a dot product, in
    # oneDAL and scikit-learn alike, so copies are only about sqrt(eps * |x|^2) apart
    atol = 1e-6 if algorithm == "brute" else 0.0
    # while 'min_samples' does not exceed the copies of a sample, its core distance
    # is zero, and so are the merges of its copies
    n_zero = np.count_nonzero(tree["value"] <= atol)
    assert n_zero == (2 * len(X) // 3 if min_samples <= 3 else 0)
    _assert_same_hierarchy(expected._single_linkage_tree_, tree, _RTOL[np.float64], atol)
    assert adjusted_rand_score(expected.labels_, result.labels_) > _MIN_ARI


@pytest.mark.parametrize(
    "n_samples,min_cluster_size,min_samples",
    [(2, 2, 1), (2, 2, None), (3, 2, 1), (3, 2, None), (3, 3, None), (5, 5, None)],
)
@pytest.mark.parametrize("allow_single_cluster", [False, True])
def test_hdbscan_few_samples(
    n_samples, min_cluster_size, min_samples, allow_single_cluster
):
    """The smallest data oneDAL takes still gives scikit-learn's hierarchy."""
    X = _hierarchy_data()[:: len(_hierarchy_data()) // n_samples][:n_samples]
    expected, result = _fit_both(
        X,
        min_cluster_size=min_cluster_size,
        min_samples=min_samples,
        allow_single_cluster=allow_single_cluster,
    )
    tree = result._single_linkage_tree_
    assert tree.shape == (n_samples - 1,)
    _assert_tree_structure(tree)
    _assert_same_hierarchy(expected._single_linkage_tree_, tree, _RTOL[np.float64])
    _assert_same_partition(expected.labels_, result.labels_)


@pytest.mark.parametrize("dataframe,queue", get_dataframes_and_queues())
@pytest.mark.parametrize("algorithm", ["brute", "kd_tree"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_hdbscan_non_finite_rows(dataframe, queue, algorithm, dtype):
    """Non-finite samples are left out, then labelled and merged as scikit-learn does.

    scikit-learn clusters the finite samples alone, labels the samples with an
    infinite value -2 with a strength of 0 and those with a NaN -3 with a NaN
    strength, and merges all of them last, at an infinite distance.
    """
    from sklearnex.preview.cluster import HDBSCAN

    X = _hierarchy_data(dtype)
    infinite, missing = [7, 50, 130], [3, 99, 200, 201]
    X[infinite[0], 0] = np.inf
    X[infinite[1], 1] = -np.inf
    X[infinite[2]] = np.inf
    X[missing[0], 2] = np.nan
    X[missing[1]] = np.nan
    X[missing[2]] = [np.nan, np.inf, 0]
    # infinities of both signs sum to NaN, which scikit-learn takes as missing
    X[missing[3]] = [np.inf, -np.inf, 0]
    finite = np.setdiff1d(np.arange(len(X)), infinite + missing)

    # scikit-learn is able to compute the centers of such data starting from 1.11
    store_centers = "both" if sklearn_check_version("1.11") else None

    def fit(data):
        data = _convert_to_dataframe(data, sycl_queue=queue, target_df=dataframe)
        hdbscan = HDBSCAN(algorithm=algorithm, store_centers=store_centers).fit(data)
        return hdbscan

    result, finite_only = fit(X), fit(X[finite])

    labels = _as_numpy(result.labels_)
    probabilities = _as_numpy(result.probabilities_)
    assert_array_equal(labels[infinite], -2)
    assert_array_equal(probabilities[infinite], 0)
    assert_array_equal(labels[missing], -3)
    assert np.all(np.isnan(probabilities[missing]))
    assert_array_equal(labels[finite], _as_numpy(finite_only.labels_))
    assert_array_equal(probabilities[finite], _as_numpy(finite_only.probabilities_))

    _assert_tree_structure(result._single_linkage_tree_)
    n_non_finite = len(infinite) + len(missing)
    assert np.all(np.isinf(result._single_linkage_tree_["value"][-n_non_finite:]))

    if store_centers:
        # the centers only depend on the finite samples
        for attribute in ("centroids_", "medoids_"):
            assert_allclose(
                _as_numpy(getattr(result, attribute)),
                _as_numpy(getattr(finite_only, attribute)),
                rtol=1e-6,
            )


@pytest.mark.skipif(
    sklearn_check_version("1.11"),
    reason="scikit-learn computes the centers of non-finite data from 1.11",
)
@pytest.mark.allow_sklearn_fallback
def test_hdbscan_non_finite_centers_fall_back():
    """Before scikit-learn 1.11 its error on the centers of non-finite data is kept."""
    X = _hierarchy_data()
    X[3, 0] = np.nan
    expected, result = _fit_both(X, store_centers="both")
    _assert_same_error(expected, result)


@pytest.mark.parametrize("dataframe,queue", get_dataframes_and_queues())
@pytest.mark.parametrize(
    "metric,metric_params", [("euclidean", None), ("manhattan", None), ("cosine", None)]
)
@pytest.mark.parametrize("cluster_selection_method", ["eom", "leaf"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_hdbscan_centers_formulas(
    dataframe, queue, metric, metric_params, cluster_selection_method, dtype
):
    """The centers follow scikit-learn's formulas on oneDAL's own clusters.

    A centroid is the mean of the samples of its cluster weighted by their
    strengths, a medoid the sample that minimizes the strength-weighted sum of the
    distances to the others.
    """
    from sklearnex.preview.cluster import HDBSCAN

    X = _hierarchy_data(dtype)
    X_df = _convert_to_dataframe(X, sycl_queue=queue, target_df=dataframe)
    hdbscan = HDBSCAN(
        metric=metric,
        metric_params=metric_params,
        cluster_selection_method=cluster_selection_method,
        store_centers="both",
    ).fit(X_df)

    labels = _as_numpy(hdbscan.labels_)
    probabilities = _as_numpy(hdbscan.probabilities_)
    centroids, medoids = _as_numpy(hdbscan.centroids_), _as_numpy(hdbscan.medoids_)
    n_clusters = labels.max() + 1
    assert n_clusters > 1
    assert centroids.shape == medoids.shape == (n_clusters, X.shape[1])

    X = X.astype(np.float64)
    for label in range(n_clusters):
        samples, weights = X[labels == label], probabilities[labels == label]
        assert_allclose(
            centroids[label],
            np.average(samples, weights=weights, axis=0),
            rtol=_RTOL[dtype],
            atol=_RTOL[dtype],
        )

        costs = pairwise_distances(samples, metric=metric) @ weights
        (member,) = np.flatnonzero(np.all(samples == medoids[label], axis=1))
        # a member within the float32 rounding of the smallest cost is as good
        rtol = 1e-4 if dtype == np.float32 else _RTOL[dtype]
        assert_allclose(costs[member], costs.min(), rtol=rtol)


_ARRAYS_LIKE = (
    [np.arange(1), array_api_strict.arange(1)]
    + (
        [dpnp.arange(1, device="gpu")]
        if dpnp_available and is_sycl_device_available("gpu")
        else []
    )
    # Note: 'move_to' has issues with Torch inputs
    # in older sklearn versions.
    + (
        [torch.arange(1, device="xpu")]
        if torch_available and torch_xpu_available and sklearn_check_version("1.10")
        else []
    )
)


@pytest.mark.skipif(
    not sklearn_check_version("1.9"),
    reason="Functionality introduced in later sklearn versions",
)
@pytest.mark.skipif(
    not _package_check_version("2.2", np.__version__),
    reason="Requires more recent NumPy version",
)
@pytest.mark.parametrize("non_finite", [False, True])
@pytest.mark.parametrize("array_input_like", _ARRAYS_LIKE)
@pytest.mark.parametrize("array_move_like", _ARRAYS_LIKE)
def test_hdbscan_move_estimator_to(
    array_input_like, array_move_like, non_finite, with_array_api
):
    # TODO: remove this skip once issue in sklearn is fixed:
    # https://github.com/scikit-learn/scikit-learn/issues/35088
    if (
        isinstance(array_move_like, array_api_strict._array_object.Array)
        and dpnp_available
        and isinstance(array_input_like, dpnp.ndarray)
        and not dpnp_to_strict_working
    ):
        pytest.skip()
    from sklearnex.preview.cluster import HDBSCAN

    X = _grouped_data()
    attributes = ["labels_", "probabilities_"]
    store_centers = None
    if non_finite:
        X[0, 0] = np.inf
        X[1, 1] = np.nan
    # before scikit-learn 1.11, centers of data with non-finite values fall back
    if not non_finite or sklearn_check_version("1.11"):
        store_centers = "both"
        attributes += ["centroids_", "medoids_"]

    xp_in, _, device_in = get_namespace_and_device(array_input_like)
    X_in = move_to(X, xp=xp_in, device=device_in)

    model = HDBSCAN(store_centers=store_centers, copy=True).fit(X_in)

    xp_move, _, device_move = get_namespace_and_device(array_move_like)
    model_moved = move_estimator_to(model, xp=xp_move, device=device_move)

    # TODO: update this once scikit-learn introduces a config option
    # to control whether the attributes are always numpy or follow 'X'
    for attr in attributes:
        assert_same_namespace(getattr(model, attr), array_input_like)
        assert_same_namespace(getattr(model_moved, attr), array_move_like)
        assert_allclose(
            _as_numpy(getattr(model_moved, attr)),
            _as_numpy(getattr(model, attr)),
            rtol=1e-6,
        )

    # the dendrogram is a record array, it stays on the host, and so does the
    # cut scikit-learn computes from it
    assert isinstance(model_moved._single_linkage_tree_, np.ndarray)
    cut = model_moved.dbscan_clustering(0.5)
    assert isinstance(cut, np.ndarray)
    assert_array_equal(cut, model.dbscan_clustering(0.5))

    attrs_orig = dir(model)
    attrs_moved = dir(model_moved)
    for attr in attrs_orig:
        assert attr in attrs_moved


@pytest.mark.skipif(
    not sklearn_check_version("1.9"),
    reason="Functionality introduced in later sklearn versions",
)
@pytest.mark.skipif(
    not _package_check_version("2.2", np.__version__),
    reason="Requires more recent NumPy version",
)
@pytest.mark.parametrize("array_move_like", _ARRAYS_LIKE)
@pytest.mark.allow_sklearn_fallback
def test_hdbscan_move_estimator_to_after_fallback(array_move_like, with_array_api):
    from sklearnex.preview.cluster import HDBSCAN

    X = _grouped_data()
    X[0, 0] = np.inf
    X[1, 1] = np.nan
    model = HDBSCAN(copy=True).fit(_csr_array(X))

    xp_move, _, device_move = get_namespace_and_device(array_move_like)
    model_moved = move_estimator_to(model, xp=xp_move, device=device_move)

    assert_same_namespace(model_moved.labels_, array_move_like)
    cut = model_moved.dbscan_clustering(0.5)
    assert isinstance(cut, np.ndarray)
    assert_array_equal(cut, model.dbscan_clustering(0.5))
