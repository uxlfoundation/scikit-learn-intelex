# ===============================================================================
# Copyright 2021 Intel Corporation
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

import warnings

import array_api_strict
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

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
from onedal.tests.utils._device_selection import (
    is_sycl_device_available,
)
from sklearnex.tests.utils.misc import assert_same_partition

if sklearn_check_version("1.9"):
    from sklearn.datasets import make_blobs
    from sklearn.utils._array_api import (
        get_namespace_and_device,
        move_estimator_to,
        move_to,
    )

    from sklearnex.tests.utils.misc import (
        assert_public_attributes_are_in_namespace,
        assert_same_attributes,
        assert_same_namespace,
    )

if dpnp_available:
    import dpnp
if torch_available:
    import torch


@pytest.mark.parametrize("dataframe,queue", get_dataframes_and_queues())
def test_sklearnex_import_dbscan(dataframe, queue):
    from sklearnex.cluster import DBSCAN

    X = np.array([[1, 2], [2, 2], [2, 3], [8, 7], [8, 8], [25, 80]])
    X = _convert_to_dataframe(X, sycl_queue=queue, target_df=dataframe)
    dbscan = DBSCAN(eps=3, min_samples=2).fit(X)
    assert "sklearnex" in dbscan.__module__

    result = _as_numpy(dbscan.labels_)
    expected = np.array([0, 0, 0, 1, 1, -1], dtype=np.int32)
    assert_allclose(expected, result)


@pytest.mark.skipif(
    not sklearn_check_version("1.9"), reason="Requires more recent scikit-learn version"
)
@pytest.mark.skipif(
    not _package_check_version("2.2", np.__version__),
    reason="Requires more recent NumPy version",
)
@pytest.mark.parametrize(
    "array_input_like",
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
    ),
)
@pytest.mark.parametrize(
    "array_move_like",
    [np.arange(1), array_api_strict.arange(1)]
    + (
        [dpnp.arange(1, device="gpu")]
        if dpnp_available and is_sycl_device_available("gpu")
        else []
    )
    + (
        [torch.arange(1, device="xpu")]
        if torch_available and torch_xpu_available and sklearn_check_version("1.10")
        else []
    ),
)
def test_dbscan_move_estimator_to(array_input_like, array_move_like, with_array_api):
    # TODO: remove this skip once issue in sklearn is fixed:
    # https://github.com/scikit-learn/scikit-learn/issues/35088
    if (
        isinstance(array_move_like, array_api_strict._array_object.Array)
        and dpnp_available
        and isinstance(array_input_like, dpnp.ndarray)
        and not dpnp_to_strict_working
    ):
        pytest.skip()
    from sklearnex.cluster import DBSCAN

    X, _ = make_blobs(n_samples=20, random_state=123)

    xp_in, _, device_in = get_namespace_and_device(array_input_like)
    X_in = move_to(X, xp=xp_in, device=device_in)

    model = DBSCAN(eps=3, min_samples=2).fit(X_in)

    xp_move, _, device_move = get_namespace_and_device(array_move_like)
    model_moved = move_estimator_to(model, xp=xp_move, device=device_move)

    assert_same_attributes(model_moved, model)
    assert_public_attributes_are_in_namespace(model, xp_in, device_in)
    assert_public_attributes_are_in_namespace(model_moved, xp_move, device_move)


def _metric_data():
    """Three tight blobs on the axes, a far outlier and a zero row.

    The blobs are far apart in every supported distance, including cosine, and
    both extra rows are noise in all of them.
    """
    rng = np.random.RandomState(0)
    centers = 10.0 * np.eye(3)
    X = np.vstack(
        [c + 0.3 * rng.standard_normal((30, 3)) for c in centers]
        + [[[5.0, 5.0, 5.0]], np.zeros((1, 3))]
    )
    return X


def _assert_same_clustering(expected, result, check_core_samples=True):
    """Check the core samples and the partition, up to a renaming of clusters."""
    if check_core_samples:
        assert_array_equal(
            _as_numpy(result.core_sample_indices_), expected.core_sample_indices_
        )
    assert_same_partition(expected.labels_, result.labels_)


def _track_onedal_fit(monkeypatch):
    """Record whether 'DBSCAN.fit' runs in oneDAL, without relying on its attributes."""
    from sklearnex.cluster import DBSCAN

    onedal_fit = DBSCAN._onedal_fit
    calls = []

    def tracked_onedal_fit(self, *args, **kwargs):
        calls.append(True)
        return onedal_fit(self, *args, **kwargs)

    monkeypatch.setattr(DBSCAN, "_onedal_fit", tracked_onedal_fit)
    return calls


@pytest.mark.skipif(
    not daal_check_version((2026, "P", 300)),
    reason="oneDAL computes only the euclidean distance before 2026.3",
)
@pytest.mark.parametrize(
    "metric,p,eps",
    [
        ("euclidean", None, 1.5),
        ("l2", None, 1.5),
        ("manhattan", None, 2.5),
        ("l1", None, 2.5),
        ("cityblock", None, 2.5),
        ("chebyshev", None, 1.0),
        ("minkowski", 1, 2.5),
        ("minkowski", 1.5, 2.0),
        ("minkowski", 2, 1.5),
        ("minkowski", 3, 1.5),
        ("cosine", None, 0.05),
    ],
)
@pytest.mark.parametrize("dataframe,queue", get_dataframes_and_queues())
def test_dbscan_metrics(monkeypatch, dataframe, queue, metric, p, eps):
    from sklearn.cluster import DBSCAN as _sklearn_DBSCAN

    from sklearnex.cluster import DBSCAN

    X = _metric_data()
    params = {"eps": eps, "min_samples": 5, "metric": metric, "p": p}
    expected = _sklearn_DBSCAN(**params).fit(X)
    # the data must exercise the noise and more than one cluster
    assert -1 in expected.labels_ and expected.labels_.max() == 2

    ran_onedal = _track_onedal_fit(monkeypatch)
    X_df = _convert_to_dataframe(X, sycl_queue=queue, target_df=dataframe)
    result = DBSCAN(**params).fit(X_df)
    assert ran_onedal
    # TODO: check the core samples on GPU too once uxlfoundation/oneDAL#4001 is merged,
    # oneDAL's GPU DBSCAN returns no core observation indices until then
    on_gpu = queue is not None and queue.sycl_device.is_gpu
    _assert_same_clustering(expected, result, check_core_samples=not on_gpu)


@pytest.mark.skipif(
    not daal_check_version((2026, "P", 500)),
    reason="oneDAL has no k-d and ball tree methods before 2026.5",
)
@pytest.mark.parametrize("algorithm", ["kd_tree", "ball_tree"])
@pytest.mark.parametrize("leaf_size", [1, 30])
@pytest.mark.parametrize(
    "metric,p,eps",
    [
        ("euclidean", None, 1.5),
        ("manhattan", None, 2.5),
        ("chebyshev", None, 1.0),
        ("minkowski", 3, 1.5),
    ],
)
@pytest.mark.parametrize("dataframe,queue", get_dataframes_and_queues())
def test_dbscan_tree_algorithms(
    monkeypatch, dataframe, queue, algorithm, leaf_size, metric, p, eps
):
    from sklearn.cluster import DBSCAN as _sklearn_DBSCAN

    from sklearnex.cluster import DBSCAN

    X = _metric_data()
    params = {"eps": eps, "min_samples": 5, "metric": metric, "p": p}
    params.update(algorithm=algorithm, leaf_size=leaf_size)
    expected = _sklearn_DBSCAN(**params).fit(X)
    assert -1 in expected.labels_ and expected.labels_.max() == 2

    ran_onedal = _track_onedal_fit(monkeypatch)
    X_df = _convert_to_dataframe(X, sycl_queue=queue, target_df=dataframe)
    result = DBSCAN(**params).fit(X_df)
    assert ran_onedal
    # TODO: check the core samples on GPU too once uxlfoundation/oneDAL#4001 is merged
    on_gpu = queue is not None and queue.sycl_device.is_gpu
    _assert_same_clustering(expected, result, check_core_samples=not on_gpu)


# scikit-learn raises for cosine with the trees, so this must fall back to it
@pytest.mark.allow_sklearn_fallback
@pytest.mark.parametrize("algorithm", ["kd_tree", "ball_tree"])
def test_dbscan_tree_algorithms_reject_cosine(monkeypatch, algorithm):
    from sklearn.cluster import DBSCAN as _sklearn_DBSCAN

    from sklearnex.cluster import DBSCAN

    X = _metric_data()
    params = {"eps": 0.05, "metric": "cosine", "algorithm": algorithm}
    with pytest.raises(ValueError) as expected:
        _sklearn_DBSCAN(**params).fit(X)
    ran_onedal = _track_onedal_fit(monkeypatch)
    with pytest.raises(ValueError) as result:
        DBSCAN(**params).fit(X)
    assert str(result.value) == str(expected.value)
    assert not ran_onedal


@pytest.mark.skipif(
    not daal_check_version((2026, "P", 300)),
    reason="oneDAL computes only the euclidean distance before 2026.3",
)
@pytest.mark.parametrize(
    "p,metric_params,eps",
    [
        (3, None, 1.5),
        (None, {"p": 3}, 1.5),
        (2, {"p": 3}, 1.5),
        (None, {"p": 1}, 2.5),
        (2, {"p": 1}, 2.5),
        (None, {"p": np.inf}, 1.0),
        (2, {"p": np.inf}, 1.0),
    ],
)
def test_dbscan_minkowski_degree(monkeypatch, p, metric_params, eps):
    from sklearn.cluster import DBSCAN as _sklearn_DBSCAN

    from sklearnex.cluster import DBSCAN

    X = _metric_data()
    params = {"eps": eps, "min_samples": 5, "metric": "minkowski", "p": p}
    params["metric_params"] = metric_params
    with warnings.catch_warnings(record=True) as expected_warnings:
        warnings.simplefilter("always")
        expected = _sklearn_DBSCAN(**params).fit(X)
    ran_onedal = _track_onedal_fit(monkeypatch)
    with warnings.catch_warnings(record=True) as result_warnings:
        warnings.simplefilter("always")
        result = DBSCAN(**params).fit(X)
    assert ran_onedal
    _assert_same_clustering(expected, result)
    # scikit-learn warns that metric_params overrides p; so must the oneDAL path
    assert [type(w.message) for w in result_warnings] == [
        type(w.message) for w in expected_warnings
    ]


@pytest.mark.skipif(
    not daal_check_version((2026, "P", 300)),
    reason="oneDAL computes only the euclidean distance before 2026.3",
)
@pytest.mark.parametrize(
    "p,metric_params,expected_label",
    [(2, {"p": 1}, -1), (1, {"p": 2}, 0), (1, {"p": 3}, 0)],
)
def test_dbscan_minkowski_degree_in_metric_params_takes_precedence(
    monkeypatch, p, metric_params, expected_label
):
    from sklearnex.cluster import DBSCAN

    # neighbors on the diagonal are 2 apart in L1 and below 1.5 for every higher degree
    X = np.repeat(np.arange(10.0)[:, None], 2, axis=1)
    params = {"eps": 1.5, "min_samples": 2, "metric": "minkowski"}
    ran_onedal = _track_onedal_fit(monkeypatch)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = DBSCAN(p=p, metric_params=metric_params, **params).fit(X)
    assert ran_onedal
    # all noise or one cluster, the opposite of what the p argument would give
    assert_array_equal(_as_numpy(result.labels_), np.full(X.shape[0], expected_label))


@pytest.mark.skipif(
    not daal_check_version((2026, "P", 300)),
    reason="oneDAL computes only the euclidean distance before 2026.3",
)
@pytest.mark.parametrize(
    "metric,eps",
    [("euclidean", 1.5), ("manhattan", 2.5), ("chebyshev", 1.0), ("cosine", 0.05)],
)
def test_dbscan_no_p_if_metric_is_not_minkowski(monkeypatch, metric, eps):
    from sklearn.cluster import DBSCAN as _sklearn_DBSCAN

    from sklearnex.cluster import DBSCAN

    X = _metric_data()
    params = {"eps": eps, "min_samples": 5, "metric": metric, "p": 3}
    expected = _sklearn_DBSCAN(**params).fit(X)
    ran_onedal = _track_onedal_fit(monkeypatch)
    result = DBSCAN(**params).fit(X)
    assert ran_onedal
    _assert_same_clustering(expected, result)


# oneDAL only receives 'p', so the Minkowski weights 'w' must fall back to scikit-learn
@pytest.mark.allow_sklearn_fallback
@pytest.mark.parametrize("p,eps", [(1, 2.5), (2, 1.5), (3, 1.5)])
def test_dbscan_minkowski_weights_in_metric_params_are_respected(monkeypatch, p, eps):
    from scipy.spatial.distance import cdist
    from sklearn.cluster import DBSCAN as _sklearn_DBSCAN

    from sklearnex.cluster import DBSCAN

    X = _metric_data()
    w = np.array([1.0, 1.0, 1e-3])
    expected = _sklearn_DBSCAN(eps=eps, min_samples=5, metric="precomputed").fit(
        cdist(X, X, metric="minkowski", p=p, w=w)
    )
    unweighted = _sklearn_DBSCAN(eps=eps, min_samples=5, metric="minkowski", p=p).fit(X)
    # the weights must change the clustering for the check to mean anything
    with pytest.raises(AssertionError):
        assert_same_partition(expected.labels_, unweighted.labels_)

    ran_onedal = _track_onedal_fit(monkeypatch)
    result = DBSCAN(
        eps=eps, min_samples=5, metric="minkowski", p=p, metric_params={"w": w}
    ).fit(X)
    assert not ran_onedal
    _assert_same_clustering(expected, result)
