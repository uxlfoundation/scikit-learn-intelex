# ==============================================================================
# Copyright Contributors to the oneDAL Project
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

import re
from contextlib import nullcontext

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy import sparse as sp
from sklearn.preprocessing import MaxAbsScaler as _sklearn_MaxAbsScaler
from sklearn.preprocessing import StandardScaler as _sklearn_StandardScaler

from daal4py.sklearn._utils import daal_check_version, sklearn_check_version
from onedal.tests.utils._dataframes_support import (
    _as_numpy,
    _assert_in_namespace,
    _convert_to_dataframe,
    assert_allclose_numpy,
    get_dataframes_and_queues,
)
from sklearnex import config_context
from sklearnex.preview.preprocessing import MaxAbsScaler, StandardScaler


@pytest.mark.parametrize("dataframe,queue", get_dataframes_and_queues())
def test_sklearnex_import_MaxAbsScaler(dataframe, queue):
    # Verify that the estimator gets properly imported from sklearnex
    rng = np.random.default_rng(seed=42)
    X = rng.random((10, 4))
    X = _convert_to_dataframe(X, sycl_queue=queue, target_df=dataframe)

    est = MaxAbsScaler().fit(X)
    assert "sklearnex" in est.__module__


@pytest.mark.parametrize("dataframe,queue", get_dataframes_and_queues())
def test_max_abs_scaler_dense_fit_transform(dataframe, queue):
    # Test parity with scikit-learn for basic fit_transform behavior
    rng = np.random.default_rng(seed=42)
    X = rng.standard_normal((50, 5))

    # Randomly scale some columns to have varying absolute max values
    X[:, 0] *= 10
    X[:, 1] *= 0.1
    X[:, 2] += 5

    X_df = _convert_to_dataframe(X, sycl_queue=queue, target_df=dataframe)

    # non-numpy array API inputs (e.g. dpnp) require array_api_dispatch
    array_api = dataframe not in ("numpy", "pandas")
    context = config_context(array_api_dispatch=True) if array_api else nullcontext()

    # Scikit-learn Baseline
    scaler_sk = _sklearn_MaxAbsScaler()
    X_trans_sk = scaler_sk.fit_transform(X)

    # Sklearnex
    scaler_ex = MaxAbsScaler()
    with context:
        X_trans_ex = scaler_ex.fit_transform(X_df)
    X_trans_ex_np = _as_numpy(X_trans_ex)

    # under array_api_dispatch, fitted attributes match the input namespace (e.g. dpnp)
    _assert_in_namespace(scaler_ex.scale_, dataframe)
    assert_allclose_numpy(scaler_ex.scale_, scaler_sk.scale_)
    assert_allclose_numpy(scaler_ex.max_abs_, scaler_sk.max_abs_)
    assert_allclose(X_trans_ex_np, X_trans_sk)


@pytest.mark.parametrize("dataframe,queue", get_dataframes_and_queues())
def test_max_abs_scaler_dense_partial_fit(dataframe, queue):
    # Test batch processing parity with native scikit-learn
    rng = np.random.default_rng(seed=42)
    X = rng.standard_normal((100, 3))

    # create batches
    X1, X2, X3 = X[:30], X[30:70], X[70:]

    # Scikit-learn baseline
    scaler_sk = _sklearn_MaxAbsScaler()
    for batch in [X1, X2, X3]:
        scaler_sk.partial_fit(batch)
    X_trans_sk = scaler_sk.transform(X)

    # non-numpy array API inputs (e.g. dpnp) require array_api_dispatch
    array_api = dataframe not in ("numpy", "pandas")
    context = config_context(array_api_dispatch=True) if array_api else nullcontext()

    # Sklearnex execution
    scaler_ex = MaxAbsScaler()
    X_df = _convert_to_dataframe(X, sycl_queue=queue, target_df=dataframe)
    with context:
        for batch in [X1, X2, X3]:
            batch_df = _convert_to_dataframe(batch, sycl_queue=queue, target_df=dataframe)
            scaler_ex.partial_fit(batch_df)

        X_trans_ex = scaler_ex.transform(X_df)
    X_trans_ex_np = _as_numpy(X_trans_ex)

    assert scaler_ex.n_samples_seen_ == scaler_sk.n_samples_seen_
    # under array_api_dispatch, fitted attributes match the input namespace (e.g. dpnp)
    _assert_in_namespace(scaler_ex.scale_, dataframe)
    assert_allclose_numpy(scaler_ex.scale_, scaler_sk.scale_)
    assert_allclose_numpy(scaler_ex.max_abs_, scaler_sk.max_abs_)
    assert_allclose(X_trans_ex_np, X_trans_sk)


@pytest.mark.parametrize("dataframe,queue", get_dataframes_and_queues("dpnp"))
def test_max_abs_scaler_array_api_dispatch(dataframe, queue):
    # Ensure properties are properly constructed as the dispatched arrays using Array API
    rng = np.random.default_rng(seed=42)
    X = rng.standard_normal((10, 4))

    X_df = _convert_to_dataframe(X, sycl_queue=queue, target_df=dataframe)

    with config_context(array_api_dispatch=True):
        est = MaxAbsScaler().fit(X_df)
        X_trans = est.transform(X_df)

    # Verify the property types respect array api execution outputs.
    # The scale_ out typically relies on standard numpy if DPCTL/DPNP isn't requested natively
    # via the context namespace, but let's just make sure it behaves normally.
    assert hasattr(est, "scale_")
    assert hasattr(est, "max_abs_")

    # scale_ must share X's namespace/device under array_api_dispatch, otherwise
    # transform mixes numpy and dpnp arrays; build the override in X's namespace.
    xp = X_df.__array_namespace__()
    est.scale_ = xp.ones(est.scale_.shape, device=X_df.device)
    with config_context(array_api_dispatch=True):
        X_trans_modified = est.transform(X_df)

    X_np = _as_numpy(X_df)
    X_trans_modified_np = _as_numpy(X_trans_modified)

    # Testing that after artificially modifying the scaler properties, the transform
    # executes normally (just returns the raw variables over 1.0 logic).
    assert_allclose(X_np, X_trans_modified_np)


@pytest.mark.parametrize("dataframe,queue", get_dataframes_and_queues())
def test_sklearnex_import_StandardScaler(dataframe, queue):
    rng = np.random.default_rng(seed=42)
    X = rng.random((10, 4))
    X = _convert_to_dataframe(X, sycl_queue=queue, target_df=dataframe)

    est = StandardScaler().fit(X)
    assert "sklearnex" in est.__module__


@pytest.mark.parametrize(
    "dataframe,queue",
    get_dataframes_and_queues(
        "numpy,pandas" if not sklearn_check_version("1.8") else None
    ),
)
def test_standard_scaler_fit_transform_inverse_transform(dataframe, queue):
    rng = np.random.default_rng(seed=42)
    X = rng.standard_normal((50, 5))
    X[:, 0] *= 10
    X[:, 1] += 5
    X_df = _convert_to_dataframe(X, sycl_queue=queue, target_df=dataframe)

    # non-numpy array API inputs (e.g. dpnp) require array_api_dispatch
    array_api = dataframe not in ("numpy", "pandas")
    context = config_context(array_api_dispatch=True) if array_api else nullcontext()

    scaler_sk = _sklearn_StandardScaler()
    X_trans_sk = scaler_sk.fit_transform(X)

    scaler_ex = StandardScaler()
    with context:
        X_trans_ex = scaler_ex.fit_transform(X_df)
        X_back = scaler_ex.inverse_transform(X_trans_ex)

    _assert_in_namespace(scaler_ex.scale_, dataframe)
    assert_allclose_numpy(scaler_ex.mean_, scaler_sk.mean_)
    assert_allclose_numpy(scaler_ex.var_, scaler_sk.var_)
    assert_allclose_numpy(scaler_ex.scale_, scaler_sk.scale_)
    assert_allclose(_as_numpy(X_trans_ex), X_trans_sk)
    assert_allclose(_as_numpy(X_back), X, atol=1e-10)


# batches after the first fall back to scikit-learn before oneDAL 2026.4
@pytest.mark.allow_sklearn_fallback
@pytest.mark.parametrize(
    "dataframe,queue",
    get_dataframes_and_queues(
        "numpy,pandas" if not sklearn_check_version("1.8") else None
    ),
)
def test_standard_scaler_dense_partial_fit(dataframe, queue):
    rng = np.random.default_rng(seed=42)
    X = rng.standard_normal((100, 3))
    batches = [X[:30], X[30:70], X[70:]]

    scaler_sk = _sklearn_StandardScaler()
    for batch in batches:
        scaler_sk.partial_fit(batch)

    array_api = dataframe not in ("numpy", "pandas")
    context = config_context(array_api_dispatch=True) if array_api else nullcontext()

    scaler_ex = StandardScaler()
    with context:
        for i, batch in enumerate(batches):
            batch_df = _convert_to_dataframe(batch, sycl_queue=queue, target_df=dataframe)
            scaler_ex.partial_fit(batch_df)
            assert hasattr(scaler_ex, "_onedal_estimator") == (
                i == 0 or daal_check_version((2026, "P", 400))
            )

    assert int(scaler_ex.n_samples_seen_) == scaler_sk.n_samples_seen_
    _assert_in_namespace(scaler_ex.scale_, dataframe)
    assert_allclose_numpy(scaler_ex.mean_, scaler_sk.mean_)
    assert_allclose_numpy(scaler_ex.var_, scaler_sk.var_)
    assert_allclose_numpy(scaler_ex.scale_, scaler_sk.scale_)


@pytest.mark.parametrize("with_mean", [True, False])
@pytest.mark.parametrize("with_std", [True, False])
def test_standard_scaler_params(with_mean, with_std):
    rng = np.random.default_rng(seed=42)
    X = rng.standard_normal((40, 4)) + 3

    scaler_sk = _sklearn_StandardScaler(with_mean=with_mean, with_std=with_std)
    scaler_ex = StandardScaler(with_mean=with_mean, with_std=with_std)
    X_trans_sk = scaler_sk.fit_transform(X)
    X_trans_ex = scaler_ex.fit_transform(X)

    for attr in ["mean_", "var_", "scale_"]:
        expected = getattr(scaler_sk, attr)
        if expected is None:
            assert getattr(scaler_ex, attr) is None
        else:
            assert_allclose(getattr(scaler_ex, attr), expected)
    assert_allclose(X_trans_ex, X_trans_sk)


@pytest.mark.parametrize("with_std", [True, False])
def test_standard_scaler_set_params_after_partial_fit(with_std):
    # fitted attributes must not change with parameters set after partial_fit
    X = np.random.default_rng(seed=42).standard_normal((40, 4))
    scaler = StandardScaler(with_std=with_std).partial_fit(X)
    scaler.set_params(with_std=not with_std)
    if with_std:
        assert_allclose(scaler.var_, X.var(axis=0))
        assert_allclose(scaler.scale_, X.std(axis=0))
    else:
        assert scaler.var_ is None and scaler.scale_ is None


@pytest.mark.allow_sklearn_fallback
@pytest.mark.parametrize(
    "X, n_samples_seen",
    [
        (np.array([[1.0, 2.0]]), 1),
        (np.array([["1", "2"], ["nan", "4"], ["3", "6"]]), [2, 3]),
    ],
)
def test_standard_scaler_fallback_inputs(X, n_samples_seen):
    # one row and NaN hidden in a string array go to scikit-learn
    scaler_ex = StandardScaler().fit(X)
    assert not hasattr(scaler_ex, "_onedal_estimator")
    assert_allclose(scaler_ex.n_samples_seen_, n_samples_seen)


@pytest.mark.allow_sklearn_fallback
@pytest.mark.parametrize("first_call", ["fit", "partial_fit"])
@pytest.mark.parametrize("refit", ["sparse", "sample_weight"])
def test_standard_scaler_refit_after_onedal(first_call, refit):
    rng = np.random.default_rng(seed=42)
    X = rng.standard_normal((20, 4))
    if refit == "sparse":
        args, kwargs = (sp.csr_matrix(X),), {}
    else:
        args, kwargs = (X,), {"sample_weight": rng.random(20)}

    # oneDAL state from the first call must not leak into a refit that falls back
    scaler_ex = StandardScaler(with_mean=False)
    getattr(scaler_ex, first_call)(rng.standard_normal((30, 4)))
    assert hasattr(scaler_ex, "_onedal_estimator")
    scaler_ex.fit(*args, **kwargs)
    assert not hasattr(scaler_ex, "_onedal_estimator")

    scaler_sk = _sklearn_StandardScaler(with_mean=False).fit(*args, **kwargs)
    assert_allclose(scaler_ex.n_samples_seen_, scaler_sk.n_samples_seen_)
    assert_allclose(scaler_ex.var_, scaler_sk.var_)
    assert_allclose(scaler_ex.scale_, scaler_sk.scale_)


@pytest.mark.allow_sklearn_fallback
@pytest.mark.parametrize("first_call", ["fit", "partial_fit"])
def test_standard_scaler_partial_fit_large_mean(first_call):
    # |mean| >> std, with single-row batches
    X = np.random.default_rng(seed=42).standard_normal((300, 3)) + 1e8
    batches = [X[:100], X[100:101], X[101:200], X[200:201], X[201:]]

    scaler = StandardScaler()
    getattr(scaler, first_call)(batches[0])
    for batch in batches[1:]:
        scaler.partial_fit(batch)

    assert hasattr(scaler, "_onedal_estimator") == daal_check_version((2026, "P", 400))
    assert int(scaler.n_samples_seen_) == X.shape[0]
    assert_allclose(scaler.mean_, X.mean(axis=0))
    assert_allclose(scaler.var_, X.var(axis=0), rtol=1e-6)


@pytest.mark.allow_sklearn_fallback
@pytest.mark.parametrize("fallback", ["sparse", "sample_weight"])
def test_standard_scaler_interleaved_partial_fit(fallback):
    rng = np.random.default_rng(seed=42)
    X1, X2, X3 = (rng.standard_normal((20, 4)) + 5 for _ in range(3))
    if fallback == "sparse":
        args, kwargs = (sp.csr_matrix(X2),), {}
    else:
        args, kwargs = (X2,), {"sample_weight": rng.random(20)}

    scaler_ex = StandardScaler(with_mean=False)
    scaler_sk = _sklearn_StandardScaler(with_mean=False)
    for scaler in [scaler_ex, scaler_sk]:
        scaler.partial_fit(X1)
        scaler.partial_fit(*args, **kwargs)
        scaler.partial_fit(X3)
    # oneDAL lacks the scikit-learn batch, so it must not be used again
    assert not hasattr(scaler_ex, "_onedal_estimator")

    assert_allclose(scaler_ex.n_samples_seen_, scaler_sk.n_samples_seen_)
    assert_allclose(scaler_ex.mean_, scaler_sk.mean_)
    assert_allclose(scaler_ex.var_, scaler_sk.var_)


@pytest.mark.allow_sklearn_fallback
@pytest.mark.parametrize(
    "params", [{"with_std": False}, {"with_mean": False, "with_std": False}]
)
def test_standard_scaler_set_params_between_partial_fits(params):
    rng = np.random.default_rng(seed=42)
    X1, X2 = rng.standard_normal((20, 4)), rng.standard_normal((30, 4))

    scaler_ex = StandardScaler().partial_fit(X1).set_params(**params).partial_fit(X2)
    scaler_sk = _sklearn_StandardScaler().partial_fit(X1).set_params(**params)
    scaler_sk.partial_fit(X2)

    n_ex, n_sk = scaler_ex.n_samples_seen_, scaler_sk.n_samples_seen_
    assert type(n_ex) is type(n_sk) and n_ex == n_sk
    for attr in ["mean_", "var_", "scale_"]:
        expected = getattr(scaler_sk, attr)
        if expected is None:
            assert getattr(scaler_ex, attr) is None
        else:
            assert_allclose(getattr(scaler_ex, attr), expected)


@pytest.mark.allow_sklearn_fallback
def test_standard_scaler_partial_fit_n_features_mismatch():
    X = np.random.default_rng(seed=42).standard_normal((20, 4))
    with pytest.raises(ValueError) as expected:
        _sklearn_StandardScaler().partial_fit(X).partial_fit(X[:, :3])
    with pytest.raises(ValueError, match=re.escape(str(expected.value))):
        StandardScaler().partial_fit(X).partial_fit(X[:, :3])
