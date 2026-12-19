# ==============================================================================
# Copyright 2024 Intel Corporation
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

import numpy as np
import pytest
from numpy.testing import assert_allclose

from daal4py.sklearn._utils import sklearn_check_version
from onedal.tests.utils._dataframes_support import (
    _convert_to_dataframe,
    get_dataframes_and_queues,
)
from sklearnex import config_context
from sklearnex.tests.utils.spmd import (
    _assert_spmd_classes_equal,
    _generate_classification_data,
    _generate_regression_data,
    _generate_statistic_data,
    _get_local_tensor,
    _mpi_libs_and_gpu_available,
    _spmd_assert_allclose,
)

if sklearn_check_version("1.9"):
    from sklearn.utils._array_api import get_namespace_and_device, move_estimator_to


@pytest.mark.skipif(
    not _mpi_libs_and_gpu_available,
    reason="GPU device and MPI libs required for test",
)
@pytest.mark.parametrize(
    "dataframe,queue",
    get_dataframes_and_queues(dataframe_filter_="dpnp,torch", device_filter_="gpu"),
)
@pytest.mark.mpi
def test_knncls_spmd_gold(dataframe, queue):
    # Import spmd and batch algo
    from sklearnex.neighbors import KNeighborsClassifier as KNeighborsClassifier_Batch
    from sklearnex.spmd.neighbors import KNeighborsClassifier as KNeighborsClassifier_SPMD

    # Create gold data and convert to dataframe
    X_train = np.array(
        [
            [0.0, 0.0],
            [0.0, 1.0],
            [1.0, 0.0],
            [0.0, 2.0],
            [2.0, 0.0],
            [0.9, 1.0],
            [0.0, -1.0],
            [-1.0, 0.0],
            [-1.0, -1.0],
        ]
    )
    y_train = np.array([0, 1, 0, 1, 0, 1, 0, 1, 0])
    X_test = np.array(
        [
            [1.0, -0.5],
            [-5.0, 1.0],
            [0.0, 1.0],
            [10.0, -10.0],
        ]
    )

    local_dpt_X_train = _convert_to_dataframe(
        _get_local_tensor(X_train), sycl_queue=queue, target_df=dataframe
    )
    local_dpt_y_train = _convert_to_dataframe(
        _get_local_tensor(y_train), sycl_queue=queue, target_df=dataframe
    )
    local_dpt_X_test = _convert_to_dataframe(
        _get_local_tensor(X_test), sycl_queue=queue, target_df=dataframe
    )

    # Ensure predictions of batch algo match spmd
    spmd_model = KNeighborsClassifier_SPMD(n_neighbors=1, algorithm="brute").fit(
        local_dpt_X_train, local_dpt_y_train
    )
    batch_model = KNeighborsClassifier_Batch(n_neighbors=1, algorithm="brute").fit(
        X_train, y_train
    )
    spmd_dists, spmd_indcs = spmd_model.kneighbors(local_dpt_X_test)
    batch_dists, batch_indcs = batch_model.kneighbors(X_test)
    spmd_result = spmd_model.predict(local_dpt_X_test)
    batch_result = batch_model.predict(X_test)

    _spmd_assert_allclose(spmd_indcs, batch_indcs)
    _spmd_assert_allclose(spmd_dists, batch_dists)
    _spmd_assert_allclose(spmd_result, batch_result)


@pytest.mark.skipif(
    not _mpi_libs_and_gpu_available,
    reason="GPU device and MPI libs required for test",
)
@pytest.mark.parametrize("n_samples", [200, 10000])
@pytest.mark.parametrize("n_features_and_classes", [(5, 2), (25, 2), (25, 10)])
@pytest.mark.parametrize("n_neighbors", [1, 5, 20])
@pytest.mark.parametrize("weights", ["uniform", "distance"])
@pytest.mark.parametrize(
    "dataframe,queue",
    get_dataframes_and_queues(dataframe_filter_="dpnp,torch", device_filter_="gpu"),
)
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.mpi
def test_knncls_spmd_synthetic(
    n_samples,
    n_features_and_classes,
    n_neighbors,
    weights,
    dataframe,
    queue,
    dtype,
    metric="euclidean",
):
    n_features, n_classes = n_features_and_classes
    # Import spmd and batch algo
    from sklearnex.neighbors import KNeighborsClassifier as KNeighborsClassifier_Batch
    from sklearnex.spmd.neighbors import KNeighborsClassifier as KNeighborsClassifier_SPMD

    # Generate data and convert to dataframe
    X_train, X_test, y_train, _ = _generate_classification_data(
        n_samples, n_features, n_classes, dtype=dtype
    )

    local_dpt_X_train = _convert_to_dataframe(
        _get_local_tensor(X_train), sycl_queue=queue, target_df=dataframe
    )
    local_dpt_y_train = _convert_to_dataframe(
        _get_local_tensor(y_train), sycl_queue=queue, target_df=dataframe
    )
    local_dpt_X_test = _convert_to_dataframe(
        _get_local_tensor(X_test), sycl_queue=queue, target_df=dataframe
    )

    # Ensure predictions of batch algo match spmd
    spmd_model = KNeighborsClassifier_SPMD(
        n_neighbors=n_neighbors, weights=weights, metric=metric, algorithm="brute"
    )
    # Configure array_api_dispatch for spmd estimator
    with config_context(array_api_dispatch=True):
        spmd_model.fit(local_dpt_X_train, local_dpt_y_train)
    batch_model = KNeighborsClassifier_Batch(
        n_neighbors=n_neighbors, weights=weights, metric=metric, algorithm="brute"
    ).fit(X_train, y_train)
    spmd_dists, spmd_indcs = spmd_model.kneighbors(local_dpt_X_test)
    batch_dists, batch_indcs = batch_model.kneighbors(X_test)
    # Configure array_api_dispatch for spmd estimator
    with config_context(array_api_dispatch=True):
        spmd_result = spmd_model.predict(local_dpt_X_test)
    batch_result = batch_model.predict(X_test)

    tol = 1e-4
    if dtype == np.float64:
        _spmd_assert_allclose(spmd_indcs, batch_indcs)
        _spmd_assert_allclose(spmd_dists, batch_dists, rtol=tol, atol=tol)
    _spmd_assert_allclose(spmd_result, batch_result)


@pytest.mark.skipif(
    not _mpi_libs_and_gpu_available,
    reason="GPU device and MPI libs required for test",
)
@pytest.mark.parametrize(
    "dataframe,queue",
    get_dataframes_and_queues(dataframe_filter_="dpnp,torch", device_filter_="gpu"),
)
@pytest.mark.mpi
def test_knncls_spmd_partial_classes(dataframe, queue):
    from sklearnex.neighbors import KNeighborsClassifier as KNeighborsClassifier_Batch
    from sklearnex.spmd.neighbors import KNeighborsClassifier as KNeighborsClassifier_SPMD

    # NOTE: sorted labels give each rank a different subset of the classes
    y_train = np.repeat([0, 1, 1, 2], 6)
    X_train = np.arange(2 * y_train.shape[0], dtype=np.float64).reshape(-1, 2)
    X_test = X_train[::3]

    local_dpt_X_train = _convert_to_dataframe(
        _get_local_tensor(X_train), sycl_queue=queue, target_df=dataframe
    )
    local_dpt_y_train = _convert_to_dataframe(
        _get_local_tensor(y_train), sycl_queue=queue, target_df=dataframe
    )
    local_dpt_X_test = _convert_to_dataframe(
        _get_local_tensor(X_test), sycl_queue=queue, target_df=dataframe
    )

    spmd_model = KNeighborsClassifier_SPMD(n_neighbors=1, algorithm="brute").fit(
        local_dpt_X_train, local_dpt_y_train
    )
    batch_model = KNeighborsClassifier_Batch(n_neighbors=1, algorithm="brute").fit(
        X_train, y_train
    )

    _assert_spmd_classes_equal(spmd_model.classes_, batch_model.classes_)
    _spmd_assert_allclose(
        spmd_model.predict(local_dpt_X_test), batch_model.predict(X_test)
    )


@pytest.mark.skipif(
    not _mpi_libs_and_gpu_available,
    reason="GPU device and MPI libs required for test",
)
@pytest.mark.parametrize(
    "dataframe,queue",
    get_dataframes_and_queues(dataframe_filter_="dpnp,torch", device_filter_="gpu"),
)
@pytest.mark.mpi
def test_knnreg_spmd_gold(dataframe, queue):
    # Import spmd and batch algo
    from sklearnex.neighbors import KNeighborsRegressor as KNeighborsRegressor_Batch
    from sklearnex.spmd.neighbors import KNeighborsRegressor as KNeighborsRegressor_SPMD

    # Create gold data and convert to dataframe
    X_train = np.array(
        [
            [0.0, 0.0],
            [0.0, 1.0],
            [1.0, 0.0],
            [0.0, 2.0],
            [2.0, 0.0],
            [1.0, 1.0],
            [0.0, -1.0],
            [-1.0, 0.0],
            [-1.0, -1.0],
        ]
    )
    y_train = np.array([3.0, 5.0, 4.0, 7.0, 5.0, 6.0, 1.0, 2.0, 0.0])
    X_test = np.array(
        [
            [1.0, -0.5],
            [-5.0, 1.0],
            [0.0, 1.0],
            [10.0, -10.0],
        ]
    )

    local_dpt_X_train = _convert_to_dataframe(
        _get_local_tensor(X_train), sycl_queue=queue, target_df=dataframe
    )
    local_dpt_y_train = _convert_to_dataframe(
        _get_local_tensor(y_train), sycl_queue=queue, target_df=dataframe
    )
    local_dpt_X_test = _convert_to_dataframe(
        _get_local_tensor(X_test), sycl_queue=queue, target_df=dataframe
    )

    # Ensure predictions of batch algo match spmd
    spmd_model = KNeighborsRegressor_SPMD(n_neighbors=1, algorithm="brute").fit(
        local_dpt_X_train, local_dpt_y_train
    )
    batch_model = KNeighborsRegressor_Batch(n_neighbors=1, algorithm="brute").fit(
        X_train, y_train
    )
    spmd_dists, spmd_indcs = spmd_model.kneighbors(local_dpt_X_test)
    batch_dists, batch_indcs = batch_model.kneighbors(X_test)
    spmd_result = spmd_model.predict(local_dpt_X_test)
    batch_result = batch_model.predict(X_test)

    _spmd_assert_allclose(spmd_indcs, batch_indcs)
    _spmd_assert_allclose(spmd_dists, batch_dists)
    _spmd_assert_allclose(spmd_result, batch_result)


@pytest.mark.skipif(
    not _mpi_libs_and_gpu_available,
    reason="GPU device and MPI libs required for test",
)
@pytest.mark.parametrize("n_samples", [200, 10000])
@pytest.mark.parametrize("n_features", [5, 25])
@pytest.mark.parametrize("n_neighbors", [1, 5, 20])
@pytest.mark.parametrize("weights", ["uniform", "distance"])
@pytest.mark.parametrize(
    "metric", ["euclidean", "manhattan", "minkowski", "chebyshev", "cosine"]
)
@pytest.mark.parametrize(
    "dataframe,queue",
    get_dataframes_and_queues(dataframe_filter_="dpnp,torch", device_filter_="gpu"),
)
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.mpi
def test_knnreg_spmd_synthetic(
    n_samples,
    n_features,
    n_neighbors,
    weights,
    metric,
    dataframe,
    queue,
    dtype,
):
    # Import spmd and batch algo
    from sklearnex.neighbors import KNeighborsRegressor as KNeighborsRegressor_Batch
    from sklearnex.spmd.neighbors import KNeighborsRegressor as KNeighborsRegressor_SPMD

    # Generate data and convert to dataframe
    X_train, X_test, y_train, _ = _generate_regression_data(
        n_samples, n_features, dtype=dtype
    )

    local_dpt_X_train = _convert_to_dataframe(
        _get_local_tensor(X_train), sycl_queue=queue, target_df=dataframe
    )
    local_dpt_y_train = _convert_to_dataframe(
        _get_local_tensor(y_train), sycl_queue=queue, target_df=dataframe
    )
    local_dpt_X_test = _convert_to_dataframe(
        _get_local_tensor(X_test), sycl_queue=queue, target_df=dataframe
    )

    # Ensure predictions of batch algo match spmd
    spmd_model = KNeighborsRegressor_SPMD(
        n_neighbors=n_neighbors, weights=weights, metric=metric, algorithm="brute"
    )
    # Configure array_api_dispatch for spmd estimator
    with config_context(array_api_dispatch=True):
        spmd_model.fit(local_dpt_X_train, local_dpt_y_train)
    batch_model = KNeighborsRegressor_Batch(
        n_neighbors=n_neighbors, weights=weights, metric=metric, algorithm="brute"
    ).fit(X_train, y_train)
    spmd_dists, spmd_indcs = spmd_model.kneighbors(local_dpt_X_test)
    batch_dists, batch_indcs = batch_model.kneighbors(X_test)
    # Configure array_api_dispatch for spmd estimator
    with config_context(array_api_dispatch=True):
        spmd_result = spmd_model.predict(local_dpt_X_test)
    batch_result = batch_model.predict(X_test)

    tol = 0.005 if dtype == np.float32 else 1e-4
    if dtype == np.float64:
        _spmd_assert_allclose(spmd_indcs, batch_indcs)
        _spmd_assert_allclose(spmd_dists, batch_dists, rtol=tol, atol=tol)
    _spmd_assert_allclose(spmd_result, batch_result, rtol=tol, atol=tol)


@pytest.mark.skipif(
    not _mpi_libs_and_gpu_available,
    reason="GPU device and MPI libs required for test",
)
@pytest.mark.parametrize(
    "dataframe,queue",
    get_dataframes_and_queues(dataframe_filter_="dpnp,torch", device_filter_="gpu"),
)
@pytest.mark.mpi
def test_knnsearch_spmd_gold(dataframe, queue):
    # Import spmd and batch algo
    from sklearnex.neighbors import NearestNeighbors as NearestNeighbors_Batch
    from sklearnex.spmd.neighbors import NearestNeighbors as NearestNeighbors_SPMD

    # Create gold data and convert to dataframe
    X_train = np.array(
        [[-1, -1], [-2, -1], [-3, -2], [1, 1], [2, 1], [3, 2], [10, 10], [9, 9]]
    )
    local_dpt_X_train = _convert_to_dataframe(
        _get_local_tensor(X_train), sycl_queue=queue, target_df=dataframe
    )

    # Ensure predictions of batch algo match spmd
    spmd_model = NearestNeighbors_SPMD(n_neighbors=2, algorithm="brute").fit(
        local_dpt_X_train
    )
    batch_model = NearestNeighbors_Batch(n_neighbors=2, algorithm="brute").fit(X_train)
    spmd_dists, spmd_indcs = spmd_model.kneighbors(local_dpt_X_train)
    batch_dists, batch_indcs = batch_model.kneighbors(X_train)

    _spmd_assert_allclose(spmd_indcs, batch_indcs)
    _spmd_assert_allclose(spmd_dists, batch_dists)


@pytest.mark.skipif(
    not _mpi_libs_and_gpu_available,
    reason="GPU device and MPI libs required for test",
)
@pytest.mark.parametrize(
    "dimensions", [{"n": 100, "m": 10, "k": 2}, {"n": 100000, "m": 100, "k": 100}]
)
@pytest.mark.parametrize(
    "dataframe,queue",
    get_dataframes_and_queues(dataframe_filter_="dpnp,torch", device_filter_="gpu"),
)
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.mpi
def test_knnsearch_spmd_synthetic(
    dimensions,
    dataframe,
    queue,
    dtype,
):
    if dimensions["n"] > 10000 and dtype == np.float32:
        pytest.skip("Skipping large float32 test due to expected precision issues")

    # Import spmd and batch algo
    from sklearnex.neighbors import NearestNeighbors as NearestNeighbors_Batch
    from sklearnex.spmd.neighbors import NearestNeighbors as NearestNeighbors_SPMD

    # Generate data and convert to dataframe
    X_train = _generate_statistic_data(dimensions["n"], dimensions["m"], dtype=dtype)

    local_dpt_X_train = _convert_to_dataframe(
        _get_local_tensor(X_train), sycl_queue=queue, target_df=dataframe
    )

    # Ensure search results of batch algo match spmd
    # Configure array_api_dispatch for spmd estimator
    with config_context(array_api_dispatch=True):
        spmd_model = NearestNeighbors_SPMD(
            n_neighbors=dimensions["k"], algorithm="brute"
        ).fit(local_dpt_X_train)
    batch_model = NearestNeighbors_Batch(
        n_neighbors=dimensions["k"], algorithm="brute"
    ).fit(X_train)
    spmd_dists, spmd_indcs = spmd_model.kneighbors(local_dpt_X_train)
    batch_dists, batch_indcs = batch_model.kneighbors(X_train)

    tol = 0.005 if dtype == np.float32 else 1e-6
    _spmd_assert_allclose(spmd_indcs, batch_indcs)
    _spmd_assert_allclose(spmd_dists, batch_dists, rtol=tol, atol=tol)


@pytest.mark.skipif(
    not _mpi_libs_and_gpu_available,
    reason="GPU device and MPI libs required for test",
)
@pytest.mark.parametrize(
    "dataframe,queue",
    get_dataframes_and_queues(dataframe_filter_="dpnp,torch", device_filter_="gpu"),
)
@pytest.mark.mpi
def test_knn_spmd_empty_kneighbors(dataframe, queue):
    # Import spmd and batch algo
    from sklearnex.neighbors import NearestNeighbors as NearestNeighbors_Batch
    from sklearnex.spmd.neighbors import (
        KNeighborsClassifier,
        KNeighborsRegressor,
        NearestNeighbors,
    )

    # Create gold data and convert to dataframe
    X_train = np.array(
        [[-1, -1], [-2, -1], [-3, -2], [1, 1], [2, 1], [3, 2], [10, 10], [9, 9]]
    )
    y_train = np.array([0, 1, 0, 1, 0, 1, 0, 1])
    local_dpt_X_train = _convert_to_dataframe(
        _get_local_tensor(X_train), sycl_queue=queue, target_df=dataframe
    )
    local_dpt_y_train = _convert_to_dataframe(
        _get_local_tensor(y_train), sycl_queue=queue, target_df=dataframe
    )

    # Run each estimator without an input to kneighbors() and ensure functionality and equivalence
    for CurrentEstimator in [KNeighborsClassifier, KNeighborsRegressor, NearestNeighbors]:
        spmd_model = CurrentEstimator(n_neighbors=1, algorithm="brute").fit(
            local_dpt_X_train, local_dpt_y_train
        )
        batch_model = NearestNeighbors_Batch(n_neighbors=1, algorithm="brute").fit(
            X_train, y_train
        )
        spmd_dists, spmd_indcs = spmd_model.kneighbors()
        batch_dists, batch_indcs = batch_model.kneighbors()

        _spmd_assert_allclose(spmd_indcs, batch_indcs)
        _spmd_assert_allclose(spmd_dists, batch_dists)


@pytest.mark.mpi
@pytest.mark.skipif(
    not _mpi_libs_and_gpu_available,
    reason="GPU device and MPI libs required for test",
)
@pytest.mark.skipif(
    not sklearn_check_version("1.9"), reason="Requires newer scikit-learn version"
)
@pytest.mark.parametrize(
    "dataframe,queue",
    get_dataframes_and_queues(dataframe_filter_="dpnp,torch", device_filter_="gpu"),
)
@pytest.mark.parametrize(
    "estimator",
    [
        "NearestNeighbors",
        "KNeighborsClassifier",
        "KNeighborsRegressor",
    ],
)
def test_knn_spmd_not_movable(dataframe, queue, estimator):
    from sklearnex.spmd import neighbors

    estimator = getattr(neighbors, estimator)(n_neighbors=2, algorithm="brute")

    rng = np.random.default_rng(seed=123)
    X = rng.standard_normal(size=(20, 3))
    y = rng.integers(2, size=X.shape[0])

    local_X = _convert_to_dataframe(
        _get_local_tensor(X), sycl_queue=queue, target_df=dataframe
    )
    local_y = _convert_to_dataframe(
        _get_local_tensor(y), sycl_queue=queue, target_df=dataframe
    )
    estimator.fit(local_X, local_y)
    xp, _, device = get_namespace_and_device(np.zeros(1))

    with pytest.raises(ValueError, match="Cannot move SPMD estimators in the KNN family"):
        move_estimator_to(estimator, xp=xp, device=device)

    xp_gpu, _, device_gpu = get_namespace_and_device(local_X)
    with pytest.raises(ValueError, match="Cannot move SPMD estimators in the KNN family"):
        move_estimator_to(estimator, xp=xp_gpu, device=device_gpu)
