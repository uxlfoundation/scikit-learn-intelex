# ===============================================================================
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
# ===============================================================================

import numpy as np
import pytest
from sklearn.covariance import EmpiricalCovariance as _sklearn_EmpiricalCovariance

from daal4py.sklearn._utils import daal_check_version, sklearn_check_version
from onedal.tests.utils._dataframes_support import (
    _assert_in_namespace,
    _convert_to_dataframe,
    array_api_frameworks,
    assert_allclose_numpy,
    dpnp_available,
    get_dataframes_and_queues,
)
from onedal.tests.utils._device_selection import is_sycl_device_available
from sklearnex.covariance import EmpiricalCovariance


@pytest.fixture
def hyperparameters(request):
    hparams = EmpiricalCovariance.get_hyperparameters("fit")

    def restore_hyperparameters():
        EmpiricalCovariance.reset_hyperparameters("fit")

    request.addfinalizer(restore_hyperparameters)
    return hparams


@pytest.mark.parametrize("dataframe,queue", get_dataframes_and_queues())
@pytest.mark.parametrize("macro_block", [None, 2])
@pytest.mark.parametrize("grain_size", [None, 2])
@pytest.mark.parametrize("assume_centered", [True, False])
def test_sklearnex_import_covariance(
    hyperparameters, dataframe, queue, macro_block, grain_size, assume_centered
):
    # Duplicating rows keeps the expected statistics and avoids the small-data fallback.
    X = np.tile([[0, 1], [0, 1], [0, 1], [0, 1], [0, 1], [0, 1]], (200, 1))

    X = _convert_to_dataframe(X, sycl_queue=queue, target_df=dataframe)
    empcov = EmpiricalCovariance(assume_centered=assume_centered)

    if daal_check_version((2025, "P", 700)):
        if macro_block is not None:
            if queue and queue.sycl_device.is_gpu:
                pytest.skip("Test for CPU-only functionality")
            hyperparameters.cpu_macro_block = macro_block
        if grain_size is not None:
            if queue and queue.sycl_device.is_gpu:
                pytest.skip("Test for CPU-only functionality")
            hyperparameters.cpu_grain_size = grain_size

    result = empcov.fit(X)

    expected_covariance = np.array([[0, 0], [0, 0]])
    expected_means = np.array([0, 0])

    if assume_centered:
        expected_covariance = np.array([[0, 0], [0, 1]])
    else:
        expected_means = np.array([0, 1])

    _assert_in_namespace(result.covariance_, dataframe)
    assert_allclose_numpy(expected_covariance, result.covariance_)
    assert_allclose_numpy(expected_means, result.location_)

    X = np.tile([[1, 2], [3, 6]], (600, 1))

    X = _convert_to_dataframe(X, sycl_queue=queue, target_df=dataframe)
    result = empcov.fit(X)

    if assume_centered:
        expected_covariance = np.array([[5, 10], [10, 20]])
    else:
        expected_covariance = np.array([[1, 2], [2, 4]])
        expected_means = np.array([2, 4])

    assert_allclose_numpy(expected_covariance, result.covariance_)
    assert_allclose_numpy(expected_means, result.location_)


def _fit_and_check_onedal_run(monkeypatch, dataframe, queue, n_samples, n_features):
    """Fit EmpiricalCovariance, compare to scikit-learn, report if oneDAL ran.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        Fixture used to track calls to ``EmpiricalCovariance._onedal_fit``.
    dataframe : str
        Name of the input data framework.
    queue : dpctl.SyclQueue or None
        SYCL queue to place the input data on.
    n_samples : int
        Number of rows in the input data.
    n_features : int
        Number of columns in the input data.

    Returns
    -------
    ran_onedal : bool
        Whether ``fit`` used the oneDAL implementation.
    """
    onedal_fit = EmpiricalCovariance._onedal_fit
    ran_onedal = False

    def tracked_onedal_fit(self, *args, **kwargs):
        nonlocal ran_onedal
        ran_onedal = True
        return onedal_fit(self, *args, **kwargs)

    monkeypatch.setattr(EmpiricalCovariance, "_onedal_fit", tracked_onedal_fit)

    X_np = np.random.default_rng(seed=123).random(size=(n_samples, n_features))
    X = _convert_to_dataframe(X_np, sycl_queue=queue, target_df=dataframe)
    est = EmpiricalCovariance().fit(X)

    ref = _sklearn_EmpiricalCovariance().fit(X_np)
    assert_allclose_numpy(est.covariance_, ref.covariance_)
    assert_allclose_numpy(est.location_, ref.location_)
    assert_allclose_numpy(est.get_precision(), ref.get_precision())
    return ran_onedal


@pytest.mark.allow_sklearn_fallback
@pytest.mark.parametrize("dataframe,queue", get_dataframes_and_queues("numpy,pandas"))
@pytest.mark.parametrize(
    "n_samples,n_features,uses_onedal",
    [(1024, 64, False), (100, 10, False), (1025, 10, True), (100, 65, True)],
)
def test_small_data_fallback(
    monkeypatch, dataframe, queue, n_samples, n_features, uses_onedal
):
    ran_onedal = _fit_and_check_onedal_run(
        monkeypatch, dataframe, queue, n_samples, n_features
    )
    assert ran_onedal == uses_onedal


# Array API inputs stay in oneDAL regardless of size.
@pytest.mark.parametrize(
    "dataframe,queue", get_dataframes_and_queues(",".join(array_api_frameworks))
)
@pytest.mark.parametrize("n_samples,n_features", [(1024, 64), (100, 10)])
def test_small_data_array_api(monkeypatch, dataframe, queue, n_samples, n_features):
    assert _fit_and_check_onedal_run(
        monkeypatch, dataframe, queue, n_samples, n_features
    )


@pytest.mark.skipif(
    not daal_check_version((2025, "P", 700)),
    reason="Functionality introduced in a later version",
)
@pytest.mark.parametrize("dataframe,queue", get_dataframes_and_queues())
@pytest.mark.parametrize("assume_centered", [True, False])
def test_non_batched_covariance(hyperparameters, dataframe, queue, assume_centered):
    if queue and queue.sycl_device.is_gpu:
        pytest.skip("Test for CPU-only functionality")

    from sklearnex.covariance import EmpiricalCovariance

    X = np.random.default_rng(seed=123).random(size=(2000, 5))

    hyperparameters.cpu_max_cols_batched = np.iinfo(np.int32).max
    res_batched = EmpiricalCovariance(assume_centered=assume_centered).fit(X).covariance_

    hyperparameters.cpu_max_cols_batched = 1
    res_non_batched = (
        EmpiricalCovariance(assume_centered=assume_centered).fit(X).covariance_
    )

    np.testing.assert_allclose(res_non_batched, res_batched)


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
    X = rng.random(size=(20, 3), dtype=np.float32)
    X_cpu = dpnp.array(X, device="cpu")
    X_gpu = dpnp.array(X, device="gpu")

    err_match = "device|queue"

    model = EmpiricalCovariance().fit(X_gpu)
    with pytest.raises(ValueError, match=err_match):
        _ = model.mahalanobis(X_cpu)
    with pytest.raises(ValueError, match=err_match):
        _ = model.error_norm(X_cpu)
    with pytest.raises(ValueError, match=err_match):
        _ = model.score(X_cpu)

    model.fit(X_cpu)
    with pytest.raises(ValueError, match=err_match):
        _ = model.mahalanobis(X_gpu)
    with pytest.raises(ValueError, match=err_match):
        _ = model.error_norm(X_gpu)
    with pytest.raises(ValueError, match=err_match):
        _ = model.score(X_gpu)
