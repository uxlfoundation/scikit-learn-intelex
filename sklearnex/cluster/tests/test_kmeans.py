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

from contextlib import nullcontext

import array_api_strict
import numpy as np
import pandas as pd
import polars as pl
import pytest
import scipy.sparse as sp
from numpy.testing import assert_allclose
from sklearn.datasets import make_blobs

if hasattr(sp, "csr_array"):
    CSR_CTOR = sp.csr_array
else:
    CSR_CTOR = sp.csr_matrix

from daal4py.sklearn._utils import _package_check_version, sklearn_check_version
from onedal import _dpc_backend
from onedal.tests.utils._dataframes_support import (
    _as_numpy,
    _assert_in_namespace,
    _convert_to_dataframe,
    assert_allclose_numpy,
    dpnp_available,
    dpnp_to_strict_working,
    get_dataframes_and_queues,
    get_queues,
    torch_available,
    torch_xpu_available,
)
from onedal.tests.utils._device_selection import is_sycl_device_available
from sklearnex import config_context
from sklearnex.cluster import KMeans
from sklearnex.tests.utils import (
    _IS_INTEL,
    assert_transform_output_matches_default,
)

if dpnp_available:
    import dpnp
if torch_available:
    import torch

if sklearn_check_version("1.9"):
    from sklearn.utils._array_api import (
        get_namespace_and_device,
        move_estimator_to,
        move_to,
    )

    from sklearnex.tests.utils.misc import assert_same_namespace


def generate_dense_dataset(n_samples, n_features, density, n_clusters):
    np.random.seed(2024 + n_samples + n_features + n_clusters)
    X, _ = make_blobs(
        n_samples=n_samples,
        n_features=n_features,
        centers=n_clusters,
        cluster_std=1.0,
        random_state=42,
    )
    mask = np.random.binomial(1, density, (n_samples, n_features))
    X = X * mask
    return X


@pytest.mark.parametrize("dataframe,queue", get_dataframes_and_queues())
@pytest.mark.parametrize("algorithm", ["lloyd", "elkan"])
@pytest.mark.parametrize("init", ["k-means++", "random"])
def test_sklearnex_import_for_dense_data(dataframe, queue, algorithm, init):
    from sklearnex.cluster import KMeans

    X_dense = generate_dense_dataset(1000, 10, 0.5, 3)
    X_dense_df = _convert_to_dataframe(X_dense, sycl_queue=queue, target_df=dataframe)

    kmeans_dense = KMeans(
        n_clusters=3, random_state=0, algorithm=algorithm, init=init
    ).fit(X_dense_df)

    assert "sklearnex" in kmeans_dense.__module__


@pytest.mark.parametrize("queue", get_queues())
@pytest.mark.parametrize("algorithm", ["lloyd", "elkan"])
@pytest.mark.parametrize("init", ["k-means++", "random"])
def test_sklearnex_import_for_sparse_data(queue, algorithm, init):
    from sklearnex.cluster import KMeans

    X_dense = generate_dense_dataset(1000, 10, 0.5, 3)
    X_sparse = CSR_CTOR(X_dense)

    kmeans_sparse = KMeans(
        n_clusters=3, random_state=0, algorithm=algorithm, init=init
    ).fit(X_sparse)

    assert "sklearnex" in kmeans_sparse.__module__


@pytest.mark.parametrize("dataframe,queue", get_dataframes_and_queues())
@pytest.mark.parametrize("algorithm", ["lloyd", "elkan"])
def test_results_on_dense_gold_data(dataframe, queue, algorithm):
    from sklearnex.cluster import KMeans

    X_train = np.array([[1, 2], [1, 4], [1, 0], [10, 2], [10, 4], [10, 0]])
    X_test = np.array([[0, 0], [12, 3]])
    X_train_df = _convert_to_dataframe(X_train, sycl_queue=queue, target_df=dataframe)
    X_test_df = _convert_to_dataframe(X_test, sycl_queue=queue, target_df=dataframe)

    kmeans = KMeans(n_clusters=2, random_state=0, algorithm=algorithm).fit(X_train_df)

    if queue and queue.sycl_device.is_gpu:
        # KMeans Init Dense GPU implementation is different from CPU
        expected_cluster_labels = np.array([0, 1], dtype=np.int32)
        expected_cluster_centers = np.array([[1.0, 2.0], [10.0, 2.0]], dtype=np.float32)
        expected_inertia = 16.0
    else:
        expected_cluster_labels = np.array([1, 0], dtype=np.int32)
        expected_cluster_centers = np.array([[10.0, 2.0], [1.0, 2.0]], dtype=np.float32)
        expected_inertia = 16.0

    _assert_in_namespace(kmeans.predict(X_test_df), dataframe)
    assert_allclose_numpy(expected_cluster_labels, kmeans.predict(X_test_df))
    assert_allclose_numpy(expected_cluster_centers, kmeans.cluster_centers_)
    assert expected_inertia == kmeans.inertia_


@pytest.mark.parametrize("queue", get_queues())
@pytest.mark.parametrize("init", ["k-means++", "random", "arraylike"])
@pytest.mark.parametrize("algorithm", ["lloyd", "elkan"])
@pytest.mark.parametrize(
    "dims", [(1000, 10, 0.95, 3), (50000, 100, 0.75, 10), (10000, 10, 0.8, 5)]
)
def test_dense_vs_sparse(queue, init, algorithm, dims):
    from sklearnex.cluster import KMeans

    if init == "random" or (not _IS_INTEL and init == "k-means++"):
        pytest.skip(f"{init} initialization for sparse K-means is non-conformant.")

    # For higher level of sparsity (smaller density) the test may fail
    n_samples, n_features, density, n_clusters = dims
    X_dense = generate_dense_dataset(n_samples, n_features, density, n_clusters)
    X_sparse = CSR_CTOR(X_dense)

    if init == "arraylike":
        np.random.seed(2024 + n_samples + n_features + n_clusters)
        init = X_dense[np.random.choice(n_samples, size=n_clusters, replace=False)]

    kmeans_dense = KMeans(
        n_clusters=n_clusters, random_state=0, init=init, algorithm=algorithm
    ).fit(X_dense)
    kmeans_sparse = KMeans(
        n_clusters=n_clusters, random_state=0, init=init, algorithm=algorithm
    ).fit(X_sparse)

    assert_allclose(
        kmeans_dense.cluster_centers_,
        kmeans_sparse.cluster_centers_,
    )


@pytest.mark.parametrize("output_format", ["set_output", "config_context"])
@pytest.mark.parametrize("transform_output", ["polars", "pandas"])
def test_transform_output_torch(output_format, transform_output):
    torch = pytest.importorskip("torch")

    X_np = generate_dense_dataset(200, 10, 0.5, 3)
    X_torch = torch.tensor(X_np, device="cpu")

    with config_context(array_api_dispatch=True):
        km = KMeans(n_clusters=3, random_state=0, n_init=1)
        if output_format == "set_output":
            km.set_output(transform=transform_output)
            km.fit(X_torch)
            result = km.transform(X_torch)
        else:
            with config_context(transform_output=transform_output):
                km.fit(X_torch)
                result = km.transform(X_torch)

    expected_type = pl.DataFrame if transform_output == "polars" else pd.DataFrame
    assert isinstance(result, expected_type)


# Only numpy and dpnp: array_api_strict + polars/pandas fails in sklearn itself.
@pytest.mark.parametrize("dataframe,queue", get_dataframes_and_queues("numpy,dpnp"))
@pytest.mark.parametrize("transform_output", ["polars", "pandas"])
def test_transform_output_gpu(dataframe, queue, transform_output):
    X_np = generate_dense_dataset(200, 10, 0.5, 3)
    X = _convert_to_dataframe(X_np, sycl_queue=queue, target_df=dataframe)

    with config_context(array_api_dispatch=True, transform_output=transform_output):
        km = KMeans(n_clusters=3, random_state=0, n_init=1)
        km.fit(X)
        result = km.transform(X)

    expected_type = pl.DataFrame if transform_output == "polars" else pd.DataFrame
    assert isinstance(result, expected_type)


# Excludes pandas (converted to numpy by validate_data, output type won't match).
@pytest.mark.parametrize(
    "dataframe,queue", get_dataframes_and_queues("numpy,dpnp,array_api")
)
def test_array_api_dispatch_output_type(dataframe, queue):
    X_np = generate_dense_dataset(200, 10, 0.5, 3)
    X = _convert_to_dataframe(X_np, sycl_queue=queue, target_df=dataframe)

    with config_context(array_api_dispatch=True):
        km = KMeans(n_clusters=3, random_state=0, n_init=1)
        km.fit(X)
        pred = km.predict(X)
        trans = km.transform(X)
        sc = km.score(X)

        assert type(pred) == type(X)
        assert type(trans) == type(X)
        assert type(km.cluster_centers_) == type(X)
        assert isinstance(sc, float)


@pytest.mark.skipif(
    not sklearn_check_version("1.9"),
    reason="Relies on functionality introduced in later scikit-learn versions.",
)
@pytest.mark.skipif(not dpnp_available, reason="Functionality to test requires DPNP.")
@pytest.mark.skipif(
    not is_sycl_device_available("gpu"), reason="Test for GPU-specific functionality."
)
def test_cov_error_on_incompatible_devices(with_array_api):
    import dpnp

    rng = np.random.default_rng(seed=123)
    X = rng.random(size=(50, 3), dtype=np.float32)
    X_cpu = dpnp.array(X, device="cpu")
    X_gpu = dpnp.array(X, device="gpu")

    err_match = "device|queue"

    model = KMeans(algorithm="lloyd").fit(X_gpu)
    with pytest.raises(ValueError, match=err_match):
        _ = model.predict(X_cpu)
    with pytest.raises(ValueError, match=err_match):
        _ = model.transform(X_cpu)
    with pytest.raises(ValueError, match=err_match):
        _ = model.score(X_cpu)

    model.fit(X_cpu)
    with pytest.raises(ValueError, match=err_match):
        _ = model.predict(X_gpu)
    with pytest.raises(ValueError, match=err_match):
        _ = model.transform(X_gpu)
    with pytest.raises(ValueError, match=err_match):
        _ = model.score(X_gpu)


@pytest.mark.parametrize("array_api", [False, True])
def test_sparse_predict_on_dense_fit(array_api):
    rng = np.random.default_rng(seed=123)
    X = rng.random(size=(50, 3), dtype=np.float32)
    X_sp = CSR_CTOR(X)

    with config_context(array_api_dispatch=array_api):
        model = KMeans().fit(X)
        sp_pred = model.predict(X_sp)
        sp_transf = model.transform(X_sp)
        sp_score = model.score(X_sp)

        dense_pred = model.predict(X)
        dense_transf = model.transform(X)
        dense_score = model.score(X)

        np.testing.assert_allclose(sp_pred, dense_pred)
        np.testing.assert_allclose(sp_transf, dense_transf, rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(sp_score, dense_score, rtol=1e-6, atol=1e-6)


def _kmeans_convert(arr, xp, device):
    """Convert a numpy array to the array-API backend ``xp`` on ``device``."""
    if xp is np:
        return arr
    return xp.asarray(arr, device=device)


# array_api_strict output conversion fails on numpy < 2.2.5: numpy < 2.2.5 returns a
# read-only fitted array that ``to_table`` cannot export through DLPack
# (BufferError); numpy >= 2.2.5 returns a writeable array, so it works there.
# TODO: remove this skip once sklearnex handles read-only arrays in the oneDAL data
# conversion so array_api_strict works on numpy < 2.2.5 as well.
_KMEANS_ARRAY_API_STRICT = pytest.param(
    array_api_strict,
    None,
    marks=pytest.mark.skipif(
        not _package_check_version("2.2.5", np.__version__),
        reason="TODO: sklearnex read-only DLPack conversion fails on numpy<2.2.5",
    ),
)

# (xp, device) array-API input combinations, CPU and GPU; device-specific entries
# are dropped at collection time when the hardware/library is unavailable.
# dpnp arrays are SYCL arrays even on "cpu", so they need a SYCL-enabled sklearnex
# build (``_dpc_backend``) to be converted -- a CPU-only build raises "installation
# does not have SYCL support". ``is_sycl_device_available`` is not enough: it uses a
# dpctl queue that succeeds regardless of whether sklearnex was built with DPC.
_KMEANS_ARRAY_API_INPUTS = (
    [(np, None), _KMEANS_ARRAY_API_STRICT]
    + ([(dpnp, "cpu")] if dpnp_available and _dpc_backend is not None else [])
    + (
        [(dpnp, "gpu")]
        if dpnp_available and _dpc_backend is not None and is_sycl_device_available("gpu")
        else []
    )
    + ([(torch, "cpu")] if torch_available else [])
    + ([(torch, "xpu")] if torch_xpu_available else [])
)


@pytest.mark.parametrize("xp,device", _KMEANS_ARRAY_API_INPUTS)
@pytest.mark.parametrize("transform_output", ["polars", "pandas"])
@pytest.mark.parametrize("method", ["transform", "fit_transform"])
def test_transform_output_matches_default(
    xp, device, transform_output, method, with_array_api
):
    X_np = generate_dense_dataset(50, 5, 0.5, 3)
    X = _kmeans_convert(X_np, xp, device)

    km = KMeans(n_clusters=3, random_state=0, n_init=1).fit(X)
    assert_transform_output_matches_default(km, X, transform_output, method)


@pytest.mark.skipif(not dpnp_available, reason="Functionality to test requires DPNP.")
@pytest.mark.parametrize("dataframe,queue", get_dataframes_and_queues("dpnp"))
@pytest.mark.parametrize("transform_output", ["polars", "pandas"])
@pytest.mark.parametrize("method", ["transform", "fit_transform"])
def test_transform_output_dpnp_no_array_api(dataframe, queue, transform_output, method):
    X_np = generate_dense_dataset(50, 5, 0.5, 3)
    X = _convert_to_dataframe(X_np, sycl_queue=queue, target_df=dataframe)

    km = KMeans(n_clusters=3, random_state=0, n_init=1).fit(X)
    assert_transform_output_matches_default(km, X, transform_output, method)


@pytest.mark.skipif(
    not is_sycl_device_available("gpu"), reason="Test for GPU-specific functionality."
)
@pytest.mark.parametrize("transform_output", ["polars", "pandas"])
@pytest.mark.parametrize("method", ["transform", "fit_transform"])
def test_transform_output_target_offload(transform_output, method):
    X_np = generate_dense_dataset(50, 5, 0.5, 3)

    with config_context(target_offload="gpu"):
        km = KMeans(n_clusters=3, random_state=0, n_init=1).fit(X_np)
        assert_transform_output_matches_default(km, X_np, transform_output, method)


def _check_kmeans_results(km, X, X_np):
    """Verify the results follow the KMeans definition, independent of which
    local optimum the backend converged to: transform gives the distance to
    each fitted centroid, predict is the closest centroid and score is the
    negative sum of squared distances to the assigned centroid."""
    centers = _as_numpy(km.cluster_centers_)
    pred = _as_numpy(km.predict(X))
    trans = _as_numpy(km.transform(X))
    sc = km.score(X)
    assert isinstance(sc, float)

    expected_distances = np.linalg.norm(X_np[:, None, :] - centers[None, :, :], axis=2)
    assert_allclose(trans, expected_distances, rtol=1e-4, atol=1e-4)
    assert_allclose(pred, trans.argmin(axis=1))
    assert_allclose(sc, -np.square(trans.min(axis=1)).sum(), rtol=1e-5)


@pytest.mark.parametrize("xp,device", _KMEANS_ARRAY_API_INPUTS)
def test_array_api_dispatch_results(xp, device, with_array_api):
    X_np = generate_dense_dataset(50, 5, 0.5, 3)
    X = _kmeans_convert(X_np, xp, device)

    km = KMeans(n_clusters=3, random_state=0, n_init=1).fit(X)
    # predict/transform/cluster_centers_ follow the input type.
    assert type(km.predict(X)) == type(X)
    assert type(km.transform(X)) == type(X)
    assert type(km.cluster_centers_) == type(X)
    _check_kmeans_results(km, X, X_np)


@pytest.mark.parametrize(
    "dataframe,queue", get_dataframes_and_queues("numpy,dpnp,array_api")
)
@pytest.mark.parametrize("init", ["k-means++", "random", "arraylike", "callable"])
@pytest.mark.parametrize("dtype,offset", [(np.float32, 1e5), (np.float64, 1e10)])
def test_constant_feature_with_large_offset(
    dataframe, queue, init, dtype, offset, with_array_api
):
    X, y = make_blobs(
        300, centers=np.array([[0, 0], [20, 0], [0, 20]]), shuffle=False, random_state=0
    )
    X = np.column_stack([np.full(300, offset), X]).astype(dtype)
    centers = np.stack([X[y == i].mean(axis=0, dtype=np.float64) for i in range(3)])
    X_df = _convert_to_dataframe(X, sycl_queue=queue, target_df=dataframe)

    if init == "arraylike":
        init = X_df[::100, :]
    elif init == "callable":
        # the callable path converts its return value with numpy
        init = lambda X, n_clusters, random_state: _as_numpy(X[::100, :])

    km = KMeans(n_clusters=3, init=init, random_state=0).fit(X_df)
    labels = _as_numpy(km.labels_)
    order = [labels[y == i][0] for i in range(3)]

    assert sorted(order) == [0, 1, 2]
    assert_allclose(labels, np.take(order, y))
    assert_allclose(_as_numpy(km.cluster_centers_)[order], centers, rtol=1e-4, atol=1e-5)
    assert_allclose(km.inertia_, np.square(X - centers[y]).sum(), rtol=1e-4)
    assert_allclose(_as_numpy(km.predict(X_df)), labels)
    assert_allclose(km.score(X_df), -km.inertia_, rtol=1e-4)


@pytest.mark.parametrize("dtype,offset", [(np.float32, 2.5e3), (np.float64, 6e7)])
def test_many_clusters_with_offset(dtype, offset):
    y = np.tile(np.arange(100), 20)
    noise = np.random.default_rng(0).normal(scale=0.1, size=y.size)
    X = np.column_stack([np.full(y.size, offset), y + noise]).astype(dtype)

    km = KMeans(n_clusters=100, init=X[:100], n_init=1).fit(X)

    assert_allclose(km.labels_, y)
    assert_allclose(km.predict(X), y)
    assert_allclose(km.score(X), -km.inertia_, rtol=1e-4)


# TODO: update this once scikit-learn introduces a config option
# to control whether the attributes are always numpy or follow 'X'
@pytest.mark.skipif(
    not sklearn_check_version("1.9"),
    reason="Functionality introduced in later sklearn versions",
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
def test_km_move_estimator_to(array_input_like, array_move_like, with_array_api):
    from sklearnex.cluster import KMeans

    # TODO: remove this skip once issue in sklearn is fixed:
    # https://github.com/scikit-learn/scikit-learn/issues/35088
    if (
        isinstance(array_move_like, array_api_strict._array_object.Array)
        and dpnp_available
        and isinstance(array_input_like, dpnp.ndarray)
        and not dpnp_to_strict_working
    ):
        pytest.skip()

    rng = np.random.default_rng(seed=123)
    X = rng.standard_normal(size=(20, 3), dtype=np.float32)

    xp_in, _, device_in = get_namespace_and_device(array_input_like)
    X_in = move_to(X, xp=xp_in, device=device_in)

    xp_move, _, device_move = get_namespace_and_device(array_move_like)
    X_move = move_to(X, xp=xp_move, device=device_move)

    km = KMeans(n_clusters=3).fit(X_in)
    km_moved = move_estimator_to(km, xp=xp_move, device=device_move)

    pred = km.predict(X_in)
    transf = km.transform(X_in)
    score = km.score(X_in)

    assert isinstance(score, float)
    assert_same_namespace(pred, array_input_like)
    assert_same_namespace(transf, array_input_like)

    pred_moved = km_moved.predict(X_move)
    transf_moved = km_moved.transform(X_move)
    score_moved = km_moved.score(X_move)

    assert isinstance(score_moved, float)
    assert_same_namespace(pred_moved, array_move_like)
    assert_same_namespace(transf_moved, array_move_like)

    np.testing.assert_array_equal(_as_numpy(pred_moved), _as_numpy(pred))
    np.testing.assert_allclose(_as_numpy(transf_moved), _as_numpy(transf), atol=1e-6)
