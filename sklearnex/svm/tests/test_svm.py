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

import pickle

import array_api_strict
import numpy as np
import pandas as pd
import pytest
import scipy
import scipy.sparse as sp
from numpy.testing import assert_allclose, assert_array_almost_equal
from sklearn.base import is_classifier
from sklearn.datasets import (
    load_diabetes,
    load_iris,
    make_classification,
    make_regression,
)

from onedal.svm.tests.test_csr_svm import check_svm_model_equal
from sklearnex import config_context

try:
    from scipy.sparse import csr_array as csr_class
except ImportError:
    from scipy.sparse import csr_matrix as csr_class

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
    host_df_modules,
    host_df_to_torch_working,
    mixed_device_params,
    torch_available,
    torch_xpu_available,
)
from onedal.tests.utils._device_selection import (
    get_queues,
    is_sycl_device_available,
    pass_if_not_implemented_for_gpu,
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

    from sklearnex.tests.utils.misc import (
        assert_public_attributes_are_in_namespace,
        assert_same_attributes,
        assert_same_namespace,
    )


@pytest.mark.parametrize("dataframe,queue", get_dataframes_and_queues())
def test_sklearnex_import_svc(dataframe, queue):
    if queue and queue.sycl_device.is_gpu:
        pytest.skip("SVC fit for the GPU sycl_queue is buggy.")
    from sklearnex.svm import SVC

    X = np.array([[-2, -1], [-1, -1], [-1, -2], [+1, +1], [+1, +2], [+2, +1]])
    y = np.array([1, 1, 1, 2, 2, 2])
    X = _convert_to_dataframe(X, sycl_queue=queue, target_df=dataframe)
    y = _convert_to_dataframe(y, sycl_queue=queue, target_df=dataframe)
    svc = SVC(kernel="linear").fit(X, y)
    assert "daal4py" in svc.__module__ or "sklearnex" in svc.__module__
    assert_allclose(_as_numpy(svc.dual_coef_), [[-0.25, 0.25]])
    assert_allclose(_as_numpy(svc.support_), [1, 3])


@pytest.mark.parametrize("dataframe,queue", get_dataframes_and_queues())
def test_sklearnex_import_nusvc(dataframe, queue):
    if queue and queue.sycl_device.is_gpu:
        pytest.skip("NuSVC fit for the GPU sycl_queue is buggy.")
    from sklearnex.svm import NuSVC

    X = np.array([[-2, -1], [-1, -1], [-1, -2], [+1, +1], [+1, +2], [+2, +1]])
    y = np.array([1, 1, 1, 2, 2, 2])
    X = _convert_to_dataframe(X, sycl_queue=queue, target_df=dataframe)
    y = _convert_to_dataframe(y, sycl_queue=queue, target_df=dataframe)
    svc = NuSVC(kernel="linear").fit(X, y)
    assert "daal4py" in svc.__module__ or "sklearnex" in svc.__module__
    assert_allclose(
        _as_numpy(svc.dual_coef_), [[-0.04761905, -0.0952381, 0.0952381, 0.04761905]]
    )
    assert_allclose(_as_numpy(svc.support_), [0, 1, 3, 4])


@pytest.mark.parametrize("dataframe,queue", get_dataframes_and_queues())
def test_sklearnex_import_svr(dataframe, queue):
    if queue and queue.sycl_device.is_gpu:
        pytest.skip("SVR fit for the GPU sycl_queue is buggy.")
    from sklearnex.svm import SVR

    X = np.array([[-2, -1], [-1, -1], [-1, -2], [+1, +1], [+1, +2], [+2, +1]])
    y = np.array([1, 1, 1, 2, 2, 2])
    X = _convert_to_dataframe(X, sycl_queue=queue, target_df=dataframe)
    y = _convert_to_dataframe(y, sycl_queue=queue, target_df=dataframe)
    svc = SVR(kernel="linear").fit(X, y)
    assert "daal4py" in svc.__module__ or "sklearnex" in svc.__module__
    assert_allclose(_as_numpy(svc.dual_coef_), [[-0.1, 0.1]])
    assert_allclose(_as_numpy(svc.support_), [1, 3])


@pytest.mark.parametrize("dataframe,queue", get_dataframes_and_queues())
def test_sklearnex_import_nusvr(dataframe, queue):
    if queue and queue.sycl_device.is_gpu:
        pytest.skip("NuSVR fit for the GPU sycl_queue is buggy.")
    from sklearnex.svm import NuSVR

    X = np.array([[-2, -1], [-1, -1], [-1, -2], [+1, +1], [+1, +2], [+2, +1]])
    y = np.array([1, 1, 1, 2, 2, 2])
    X = _convert_to_dataframe(X, sycl_queue=queue, target_df=dataframe)
    y = _convert_to_dataframe(y, sycl_queue=queue, target_df=dataframe)
    svc = NuSVR(kernel="linear", nu=0.9).fit(X, y)
    assert "daal4py" in svc.__module__ or "sklearnex" in svc.__module__
    assert_allclose(
        _as_numpy(svc.dual_coef_), [[-1.0, 0.611111, 1.0, -0.611111]], rtol=1e-3
    )
    assert_allclose(_as_numpy(svc.support_), [1, 2, 3, 5])


@pass_if_not_implemented_for_gpu(reason="csr svm is not implemented")
@pytest.mark.parametrize(
    "queue",
    get_queues("cpu")
    + [
        pytest.param(
            get_queues("gpu"),
            marks=pytest.mark.xfail(
                reason="raises UnknownError for linear and rbf, "
                "Unimplemented error with inconsistent error message "
                "for poly and sigmoid"
            ),
        )
    ],
)
@pytest.mark.parametrize("kernel", ["linear", "rbf", "poly", "sigmoid"])
def test_binary_dataset(queue, kernel):
    from sklearnex import config_context
    from sklearnex.svm import SVC

    X, y = make_classification(n_samples=80, n_features=20, n_classes=2, random_state=0)
    sparse_X = sp.csr_matrix(X)

    dataset = sparse_X, y, sparse_X
    with config_context(target_offload=queue):
        clf0 = SVC(kernel=kernel)
        clf1 = SVC(kernel=kernel)
        check_svm_model_equal(queue, clf0, clf1, *dataset)


@pytest.mark.parametrize("kernel", ["linear", "rbf", "poly", "sigmoid"])
def test_iris(kernel):
    from sklearnex.svm import SVC

    iris = load_iris()
    rng = np.random.RandomState(0)
    perm = rng.permutation(iris.target.size)
    iris.data = iris.data[perm]
    iris.target = iris.target[perm]
    sparse_iris_data = sp.csr_matrix(iris.data)

    dataset = sparse_iris_data, iris.target, sparse_iris_data

    clf0 = SVC(kernel=kernel, C=0.01)
    clf1 = SVC(kernel=kernel, C=0.01)
    check_svm_model_equal(None, clf0, clf1, *dataset, decimal=2)


@pytest.mark.parametrize("kernel", ["linear", "rbf", "poly", "sigmoid"])
def test_diabetes(kernel):
    from sklearnex.svm import SVR

    if kernel == "sigmoid":
        pytest.skip("Sparse sigmoid kernel function is buggy.")
    diabetes = load_diabetes()

    sparse_diabetes_data = sp.csr_matrix(diabetes.data)
    dataset = sparse_diabetes_data, diabetes.target, sparse_diabetes_data

    clf0 = SVR(kernel=kernel, C=0.1)
    clf1 = SVR(kernel=kernel, C=0.1)
    check_svm_model_equal(None, clf0, clf1, *dataset)


# https://github.com/uxlfoundation/scikit-learn-intelex/issues/1880
def test_works_with_unsorted_indices():
    from sklearnex.svm import SVC

    X = csr_class(
        (
            np.array(
                [0.44943642, 0.6316672, 0.6316672, 0.44943642, 0.6316672, 0.6316672]
            ),
            np.array([1, 4, 3, 1, 2, 0], dtype=np.int32),
            np.array([0, 3, 6], dtype=np.int32),
        ),
        shape=(2, 5),
    )
    y = np.array([1, 0])
    X_test_single = np.array([[1, 0, 0, 0, 0]], dtype=np.float64)
    X_test_multi = np.array([[1, 0, 0, 0, 0], [1, 0, 0, 0, 0]], dtype=np.float64)
    model = SVC(probability=True).fit(X, y)
    pred_single = model.predict_proba(X_test_single)
    pred_multi = model.predict_proba(X_test_multi)[0]
    np.testing.assert_array_equal(
        pred_single.reshape(-1),
        pred_multi.reshape(-1),
    )


@pass_if_not_implemented_for_gpu(reason="class weights are not implemented")
@pytest.mark.parametrize(
    "queue",
    get_queues("cpu")
    + [
        pytest.param(
            get_queues("gpu"),
            marks=pytest.mark.xfail(
                reason="class weights are not implemented but the error is not raised"
            ),
        )
    ],
)
def test_class_weight(queue):
    from sklearnex.svm import SVC, NuSVC

    for estimator in [SVC, NuSVC]:
        X = np.array(
            [[-2, -1], [-1, -1], [-1, -2], [1, 1], [1, 2], [2, 1]], dtype=np.float64
        )
        y = np.array([0, 0, 0, 1, 1, 1], dtype=np.float64)

        clf = estimator(class_weight={0: 0.1})
        with config_context(target_offload=queue):
            clf.fit(X, y)
            assert_array_almost_equal(clf.predict(X).ravel(), [1] * 6)


# TODO: extend this test to cover multi-class scenarios once
# oneDAL multi-class model creation without fitting is fixed,
# and test also different arguments for 'decision_function_shape'.
@pytest.mark.allow_sklearn_fallback
@pytest.mark.parametrize("kernel", ["linear", "rbf"])
@pytest.mark.parametrize("gamma", ["auto", "scale"])
@pytest.mark.parametrize("n_classes", [0, 2])  # 0 == regression
@pytest.mark.parametrize("nu_class", [False, True])
@pytest.mark.parametrize("sparse", [False, True])
def test_predict_after_fallback(kernel, gamma, n_classes, nu_class, sparse):
    if kernel == "linear" and gamma != "auto":
        pytest.skip()

    from sklearnex import svm

    rng = np.random.default_rng(seed=123)
    if sparse:
        if _package_check_version("1.15", scipy.__version__):
            X = sp.random(100, 4, 0.1, rng=rng, format="csr")
        else:
            X = sp.random(100, 4, 0.1, random_state=456, format="csr")
    else:
        X = rng.standard_normal(size=(100, 4))
    if n_classes == 0:  # regressor
        y = rng.standard_normal(size=X.shape[0])
    else:
        y = rng.integers(n_classes, size=X.shape[0])
    w = rng.standard_gamma(1, size=X.shape[0])
    w[0] = -1.0

    est_name = ("Nu" if nu_class else "") + "SV" + ("C" if n_classes else "R")
    model = getattr(svm, est_name)(kernel=kernel, gamma=gamma)
    model.fit(X, y, w)
    assert not hasattr(model, "_onedal_estimator")

    model_fresh = pickle.loads(pickle.dumps(model))

    pred = model.predict(X)
    assert hasattr(model, "_onedal_estimator")

    pred_fresh = model_fresh.predict(X)
    assert hasattr(model_fresh, "_onedal_estimator")

    # Note: this differs from the above in that it should
    # have create a oneDAL estimator by this point
    model_deser = pickle.loads(pickle.dumps(model))
    pred_deser = model_deser.predict(X)
    assert hasattr(model_deser, "_onedal_estimator")

    np.testing.assert_almost_equal(pred, pred_fresh)
    np.testing.assert_almost_equal(pred, pred_deser)

    # This reuses scikit-learn classes with attributes from
    # sklearnex in order to verify that predictions match.
    from sklearn import svm as skl_svm

    model_skl = getattr(skl_svm, est_name)()
    model_skl.__dict__.update(**model.__dict__)
    # These are internal attributes that scikit-learn uses but sklearnex doesn't.
    # Note that oneDAL models are never supposed to offload predictions to
    # scikit-learn, so they do not need to define them when there's no fallback.
    if n_classes == 2:
        model_skl._dual_coef_ = -model.dual_coef_
        model_skl._intercept_ = -model.intercept_
    else:
        model_skl._dual_coef_ = model.dual_coef_
        model_skl._intercept_ = model.intercept_
    model_skl.support_vectors_ = model.support_vectors_
    model_skl.dual_coef_ = model.dual_coef_
    model_skl.intercept_ = model.intercept_
    assert model_skl.__class__ != model.__class__

    pred_skl = model_skl.predict(X)
    np.testing.assert_allclose(pred, pred_skl)

    if n_classes > 0:
        decision_fn = model.decision_function(X)
        decision_fn_skl = model_skl.decision_function(X)
        np.testing.assert_allclose(decision_fn, decision_fn_skl)


@pytest.mark.allow_sklearn_fallback
@pytest.mark.parametrize("decision_function_shape", ["ovr", "ovo"])
def test_multi_class_prediction_after_fallback(decision_function_shape):
    from sklearnex.svm import SVC

    rng = np.random.default_rng(seed=123)
    X = rng.standard_normal(size=(150, 4))
    y = rng.integers(3, size=X.shape[0])
    w = rng.standard_gamma(1, size=X.shape[0])
    w[0] = -1.0

    model = SVC(decision_function_shape=decision_function_shape).fit(X, y, w)
    assert not hasattr(model, "_onedal_estimator")

    pred = model.predict(X)
    if daal_check_version((2026, "P", 300)):
        assert hasattr(model, "_onedal_estimator")
    else:
        assert not hasattr(model, "_onedal_estimator")
    assert np.unique(pred).shape[0] == 3

    decision_fn = model.decision_function(X)
    if daal_check_version((2026, "P", 300)):
        assert hasattr(model, "_onedal_estimator")
    else:
        assert not hasattr(model, "_onedal_estimator")
    assert decision_fn.shape[0] == X.shape[0]
    assert decision_fn.shape[1] == 3


@pytest.mark.allow_sklearn_fallback
def test_multiple_calls_to_fit():
    from sklearnex.svm import SVC

    rng = np.random.default_rng(seed=123)
    X = rng.standard_normal(size=(50, 4))
    y = rng.integers(2, size=X.shape[0])
    w = rng.standard_gamma(1, size=X.shape[0])
    w[0] = -1.0

    model = SVC(kernel="linear").fit(X, y).fit(X, y, w)
    decision_fn = model.decision_function(X)
    expected_decision_fn = X @ model.coef_.reshape(-1) + model.intercept_.reshape(-1)

    np.testing.assert_almost_equal(decision_fn, expected_decision_fn)


# These mimic the behavior of sklearn. If their behavior changes,
# these tests will been to be modified too
@pytest.mark.parametrize("estimator", ["SVC", "SVR", "NuSVC", "NuSVR"])
@pytest.mark.parametrize(
    "X_xp, array_api",
    [(np, False), (np, True)]
    + (
        [(array_api_strict, False), (array_api_strict, True)]
        if _package_check_version("2.0", np.__version__)
        else []
    )
    + ([(torch, True)] if torch_available else [])
    + ([(dpnp, True), (dpnp, False)] if dpnp_available else []),
)
def test_error_on_sparse_predict_with_dense_fit(estimator, X_xp, array_api):
    from sklearnex import svm

    rng = np.random.default_rng(seed=123)
    if _package_check_version("1.15", scipy.__version__):
        X_sp = sp.random(100, 10, 0.3, rng=rng, format="csr")
    else:
        X_sp = sp.random(100, 10, 0.3, random_state=rng, format="csr")
    X = X_sp.toarray()
    y = rng.integers(2, size=X.shape[0])

    X = X_xp.from_dlpack(X)
    y = X_xp.from_dlpack(y)

    with config_context(array_api_dispatch=array_api):
        model = getattr(svm, estimator)().fit(X, y)
        with pytest.raises(ValueError):
            model.predict(X_sp)
        if is_classifier(model):
            with pytest.raises(ValueError):
                model.decision_function(X_sp)


@pytest.mark.parametrize("estimator", ["SVC", "SVR", "NuSVC", "NuSVR"])
@pytest.mark.parametrize("array_api", [False, True])
def test_dense_predict_on_sparse_fit_works(estimator, array_api):
    from sklearnex import svm

    rng = np.random.default_rng(seed=123)
    if _package_check_version("1.15", scipy.__version__):
        X_sp = sp.random(100, 10, 0.3, rng=rng, format="csr")
    else:
        X_sp = sp.random(100, 10, 0.3, random_state=rng, format="csr")
    X = X_sp.toarray()
    y = rng.integers(2, size=X.shape[0])

    with config_context(array_api_dispatch=array_api):
        model = getattr(svm, estimator)().fit(X_sp, y)
        pred_dense = model.predict(X)
        pred_sp = model.predict(X_sp)
        np.testing.assert_allclose(pred_dense, pred_sp)
        if is_classifier(model):
            df_dense = model.decision_function(X)
            df_sp = model.decision_function(X_sp)
            np.testing.assert_allclose(df_dense, df_sp)


@pytest.mark.skipif(
    not sklearn_check_version("1.9"),
    reason="Functionality introduced in later scikit-learn versions.",
)
@pytest.mark.skipif(
    not _package_check_version("2.1", np.__version__),
    reason="Array API functionality requires more recent version of NumPy.",
)
@pytest.mark.parametrize("X_xp", [np, pd, array_api_strict])
@pytest.mark.parametrize("y_xp", [np, pd, array_api_strict])
@pytest.mark.parametrize("w_xp", [None, np, pd, array_api_strict])
@pytest.mark.parametrize("class_weight", [None, "balanced"])
@pytest.mark.parametrize("n_classes", [0, 2, 3])  # 0 == regression
@pytest.mark.parametrize("nu_class", [False, True])
def test_svm_mixed_array_namespaces(
    X_xp, y_xp, w_xp, class_weight, n_classes, nu_class, with_array_api
):
    if class_weight is not None and n_classes == 0:
        pytest.skip()
    rng = np.random.default_rng(seed=123)
    X = rng.standard_normal(size=(50, 4))
    if n_classes == 0:  # regressor
        y = rng.standard_normal(size=X.shape[0])
    else:
        y = rng.integers(n_classes, size=X.shape[0])
    if w_xp is None:
        w = None
    else:
        w = rng.standard_gamma(1, size=X.shape[0])

    if X_xp is pd:
        X = pd.DataFrame(X)
    else:
        X = X_xp.asarray(X)
    if y_xp is pd:
        if n_classes != 0:
            y = np.array(["a", "b", "c"])[y]
        y = pd.Series(y)
    else:
        y = y_xp.asarray(y)
    if w_xp is pd:
        w = pd.Series(w)
    elif w_xp is not None:
        w = w_xp.asarray(w)

    from sklearnex import svm

    est_name = ("Nu" if nu_class else "") + "SV" + ("C" if n_classes else "R")
    model = getattr(svm, est_name)()
    if class_weight is not None:
        model.set_params(class_weight=class_weight)

    model.fit(X, y, w)
    pred = model.predict(X)
    _ = model.score(X, y, w)

    if n_classes == 0:
        assert pred.__class__ == (X.__class__ if X_xp is not pd else np.ndarray)
    else:
        if y_xp is pd:
            assert isinstance(model.classes_, np.ndarray)
        else:
            assert model.classes_.__class__ == y.__class__
        decision_scores = model.decision_function(X)
        if X_xp is pd:
            assert isinstance(decision_scores, np.ndarray)
        else:
            assert decision_scores.__class__ == X.__class__

    if n_classes != 0:
        if y_xp is pd:
            y_xp = np
        pred_is_correct = y_xp.astype(y_xp.asarray(pred == y), y_xp.float32)
        assert y_xp.sum(pred_is_correct) >= (0.25 * int(X.shape[0]))


# Note: SVR does not support running on GPU. Hence, this only tries cases
# in which 'X' is on a CPU device. If GPU support gets added in the future,
# it should also test cases where 'X' is on GPU.
@pytest.mark.skipif(
    not sklearn_check_version("1.9"),
    reason="Functionality introduced in later scikit-learn versions.",
)
@pytest.mark.skipif(
    not is_sycl_device_available("gpu"), reason="Test checks GPU-specific functionality."
)
@pytest.mark.parametrize(
    "X_xp, X_device, y_xp, y_device, w_xp, w_device",
    mixed_device_params(include_host_df_y=True, include_weight=True, x_devices=("cpu",)),
)
@pytest.mark.parametrize(
    "estimator_class",
    [
        "SVR",
        "NuSVR",
    ],
)
def test_svr_mixed_devices(
    X_xp, y_xp, X_device, y_device, w_xp, w_device, estimator_class, with_array_api
):
    # Re-enable this once bug in scikit-learn is solved:
    # https://github.com/scikit-learn/scikit-learn/issues/34046
    if (
        not host_df_to_torch_working
        and (torch_available and X_xp is torch)
        and (y_xp in host_df_modules or w_xp in host_df_modules)
    ):
        pytest.skip("Bug in scikit-learn")
    from sklearnex import svm

    model = getattr(svm, estimator_class)()

    rng = np.random.default_rng(seed=123)
    X = rng.standard_normal(size=(50, 4))
    y = rng.standard_normal(size=X.shape[0])
    w = rng.standard_gamma(1, size=X.shape[0]) if w_xp is not None else None

    X = X_xp.asarray(X, device=X_device)
    if y_xp in host_df_modules:
        y = y_xp.Series(y)
    else:
        y = y_xp.asarray(y, device=y_device)
    if w_xp in host_df_modules:
        w = w_xp.Series(w)
    elif w_xp is not None:
        w = w_xp.asarray(w, device=w_device)

    model.fit(X, y, w)
    pred = model.predict(X)
    assert pred.__class__ == X.__class__
    _ = model.score(X, y, w)


@pytest.mark.skipif(
    not sklearn_check_version("1.9"),
    reason="Functionality introduced in later scikit-learn versions.",
)
@pytest.mark.skipif(
    not is_sycl_device_available("gpu"), reason="Test checks GPU-specific functionality."
)
@pytest.mark.parametrize(
    "X_xp, X_device, y_xp, y_device", mixed_device_params(include_host_df_y=True)
)
def test_svc_mixed_devices(X_xp, X_device, y_xp, y_device, with_array_api):
    from sklearnex.svm import SVC

    model = SVC()

    rng = np.random.default_rng(seed=123)
    X = rng.standard_normal(size=(50, 4))
    y = rng.integers(2, size=X.shape[0])

    X = X_xp.asarray(X, device=X_device)
    if y_xp in host_df_modules:
        y = y_xp.Series(np.array(["a", "b"])[y])
    else:
        y = y_xp.asarray(y, device=y_device)

    model.fit(X, y)
    pred = model.predict(X)
    if y_xp in host_df_modules:
        assert isinstance(pred, np.ndarray)
    else:
        assert pred.__class__ == y.__class__
    decision_scores = model.decision_function(X)
    assert decision_scores.__class__ == X.__class__
    _ = model.score(X, y)


@pytest.mark.allow_sklearn_fallback
@pytest.mark.parametrize("sparse", [False, True])
@pytest.mark.parametrize("kernel", ["rbf", "linear"])
@pytest.mark.parametrize("estimator", ["SVC", "NuSVC", "SVR", "NuSVR"])
@pytest.mark.parametrize("multiclass", [False, True])
def test_svm_reconstruction_after_fallback(sparse, kernel, estimator, multiclass):
    if multiclass and estimator.endswith("R"):
        pytest.skip()
    from sklearn.datasets import make_classification, make_regression

    from sklearnex import svm

    if estimator.endswith("C"):
        X, y = make_classification(
            n_samples=50,
            n_features=4,
            n_classes=3 if multiclass else 2,
            n_clusters_per_class=1,
            random_state=123,
        )
    else:
        X, y = make_regression(n_samples=50, n_features=4, random_state=123)
    if sparse:
        X = csr_class(X)
    # These weights are made up like this in order to trigger a fallback to sklearn
    w = np.r_[-np.ones(10), np.ones(40)]

    model = getattr(svm, estimator)(kernel=kernel).fit(X, y, w)
    assert not hasattr(model, "_onedal_estimator")
    model_ser1 = pickle.loads(pickle.dumps(model))

    if estimator.endswith("C"):
        df = model.decision_function(X)
        assert hasattr(model, "_onedal_estimator")
        if multiclass:
            assert df.shape[1] == 3
        else:
            assert len(df.shape) == 1
        df_deser = model_ser1.decision_function(X)
        np.testing.assert_almost_equal(df_deser, df)
    else:
        pred = model.predict(X)
        assert hasattr(model, "_onedal_estimator")
        pred_deser = model_ser1.predict(X)
        np.testing.assert_almost_equal(pred_deser, pred)

    assert hasattr(model_ser1, "_onedal_estimator")
    model_ser2 = pickle.loads(pickle.dumps(model))

    if estimator.endswith("C"):
        df_deser = model_ser2.decision_function(X)
        np.testing.assert_almost_equal(df_deser, df)
    else:
        pred_deser = model_ser2.predict(X)
        np.testing.assert_almost_equal(pred_deser, pred)
    assert hasattr(model_ser2, "_onedal_estimator")


def test_sparse_support_vectors_retain_shape():
    from sklearnex.svm import SVC

    X, y = make_classification(n_samples=20, n_features=5, random_state=123)
    X = np.c_[X, np.zeros((X.shape[0], 10))]
    X_sp = csr_class(X, shape=X.shape)
    model = SVC().fit(X_sp, y)
    assert model.support_vectors_.shape[1] == X.shape[1]

    # Just to check that no error is produced
    _ = model.predict(X_sp)


# Note: in general, the optimal solution for an SVM classification
# problem cannot have zero support vectors, so this only tests SVR.
@pytest.mark.allow_sklearn_fallback
@pytest.mark.parametrize("sparse", [False, True])
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_prediction_after_fallback_with_zero_support_vectors(
    sparse, dtype, with_array_api
):
    from sklearnex.svm import SVR

    rng = np.random.default_rng(seed=123)
    X = np.zeros((100, 3)).astype(dtype)
    y = np.repeat(10, X.shape[0]) + rng.standard_normal(size=X.shape[0]).astype(dtype)
    w = np.r_[-np.ones(1), np.ones(X.shape[0] - 1)].astype(dtype)

    if sparse:
        X = csr_class(X)

    model = SVR(kernel="linear", C=1e-10, epsilon=100).fit(X, y, w)
    assert not hasattr(model, "_onedal_estimator")

    pred = model.predict(X)
    assert pred.shape[0] == X.shape[0]
    np.testing.assert_almost_equal(pred, model.intercept_[0])


# Adapted from scikit-learn tests
@pytest.mark.allow_sklearn_fallback
@pytest.mark.parametrize("sparse", [False, True])
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_prediction_with_zero_support_vectors_no_fit_fallback(sparse, dtype):
    from sklearn.svm import SVR as _sklearn_SVR

    from sklearnex.svm import SVR

    if sparse:
        X = csr_class([[0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0], [0, 0, 0, 1]]).astype(
            dtype
        )
        y = np.array([0.04, 0.04, 0.10, 0.16]).astype(dtype)
        model = SVR(kernel="linear")
        model_sklearn = _sklearn_SVR(kernel="linear")
    else:
        X = np.zeros((20, 3)).astype(dtype)
        y = np.ones(X.shape[0]).astype(dtype)
        model = SVR()
        model_sklearn = _sklearn_SVR()
    model.fit(X, y)
    model_sklearn.fit(X, y)
    assert model.support_vectors_.shape[0] == 0

    np.testing.assert_array_equal(
        model.support_vectors_.shape, model_sklearn.support_vectors_.shape
    )
    np.testing.assert_array_equal(model.dual_coef_.shape, model_sklearn.dual_coef_.shape)
    np.testing.assert_array_equal(model.n_support_.shape, model_sklearn.n_support_.shape)
    np.testing.assert_array_equal(model.intercept_.shape, model_sklearn.intercept_.shape)
    if hasattr(model_sklearn, "coef_"):
        np.testing.assert_array_equal(model.coef_.shape, model_sklearn.coef_.shape)

    np.testing.assert_almost_equal(model.intercept_, model_sklearn.intercept_)
    # Skipped due to memory safety errors on scikit-learn, May be re-enabled
    # if those are solved. Issues in scikit-learn seem more likely to manifest
    # under free-threaded builds.
    # np.testing.assert_almost_equal(model.n_support_, model_sklearn.n_support_)

    pred_sklearn = model_sklearn.predict(X)
    pred = model.predict(X)
    np.testing.assert_almost_equal(pred, pred_sklearn)

    model_deser = pickle.loads(pickle.dumps(model))
    pred_deser = model_deser.predict(X)
    np.testing.assert_almost_equal(pred_deser, pred_sklearn)

    if sklearn_check_version("1.9"):
        xp, _, device = get_namespace_and_device(X)
        model_moved = move_estimator_to(model, xp=xp, device=device)
        pred_moved = model_moved.predict(X)
        np.testing.assert_almost_equal(pred_moved, pred_sklearn)


# Note: multi-class is not tested here because the impact of changing the
# intercepts is not so easily predictable.
@pytest.mark.parametrize("sparse", [False, True])
@pytest.mark.parametrize("kernel", ["rbf", "linear"])
@pytest.mark.parametrize("estimator", ["SVC", "NuSVC", "SVR", "NuSVR"])
def test_prediction_after_attribute_reassignment(sparse, kernel, estimator):
    from sklearn.datasets import make_classification, make_regression

    from sklearnex import svm

    if estimator.endswith("C"):
        X, y = make_classification(
            n_samples=50,
            n_features=4,
            n_classes=2,
            n_clusters_per_class=1,
            random_state=123,
        )
    else:
        X, y = make_regression(n_samples=50, n_features=4, random_state=123)
    if sparse:
        X = csr_class(X)

    model = getattr(svm, estimator)(kernel=kernel).fit(X, y)
    if estimator.endswith("R"):
        pred_orig = model.predict(X)
    else:
        pred_orig = model.decision_function(X)
    model.intercept_ += 1.0

    model_ser = pickle.loads(pickle.dumps(model))

    if estimator.endswith("R"):
        pred_plus1 = model.predict(X)
        pred_plus1_deser = model_ser.predict(X)
    else:
        pred_plus1 = model.decision_function(X)
        pred_plus1_deser = model_ser.decision_function(X)

    np.testing.assert_almost_equal(pred_plus1, pred_orig + 1)
    np.testing.assert_almost_equal(pred_plus1_deser, pred_orig + 1)


@pytest.mark.allow_sklearn_fallback
@pytest.mark.skipif(
    not sklearn_check_version("1.9"),
    reason="Functionality introduced in later sklearn versions",
)
@pytest.mark.skipif(
    not _package_check_version("2.2", np.__version__),
    reason="Requires more recent NumPy version",
)
@pytest.mark.parametrize(
    "estimator",
    ["SVC", "SVR", "NuSVC", "NuSVR"],
)
@pytest.mark.parametrize(
    "array_input_like,input_is_gpu",
    [(np.arange(1), False), (array_api_strict.arange(1), False)]
    + (
        [(dpnp.arange(1, device="gpu"), True)]
        if dpnp_available and is_sycl_device_available("gpu")
        else []
    )
    # Note: 'move_to' has issues with Torch inputs
    # in older sklearn versions.
    + (
        [(torch.arange(1, device="xpu"), True)]
        if torch_available and torch_xpu_available and sklearn_check_version("1.10")
        else []
    ),
)
@pytest.mark.parametrize(
    "array_move_like,move_is_gpu",
    [(np.arange(1), False), (array_api_strict.arange(1), False)]
    + (
        [(dpnp.arange(1, device="gpu"), True)]
        if dpnp_available and is_sycl_device_available("gpu")
        else []
    )
    + (
        [(torch.arange(1, device="xpu"), True)]
        if torch_available and torch_xpu_available and sklearn_check_version("1.10")
        else []
    ),
)
@pytest.mark.parametrize("n_classes", [2, 3])
@pytest.mark.parametrize("kernel", ["rbf", "linear"])
def test_svm_move_estimator_to(
    estimator,
    array_input_like,
    input_is_gpu,
    array_move_like,
    move_is_gpu,
    n_classes,
    kernel,
    with_array_api,
):
    if n_classes > 2 and estimator.endswith("R"):
        pytest.skip()
    if input_is_gpu and (
        estimator.endswith("R") or n_classes > 2 or estimator.startswith("Nu")
    ):
        pytest.skip()
    from sklearnex import svm

    # TODO: remove this skip once issue in sklearn is fixed:
    # https://github.com/scikit-learn/scikit-learn/issues/35088
    if (
        isinstance(array_move_like, array_api_strict._array_object.Array)
        and dpnp_available
        and isinstance(array_input_like, dpnp.ndarray)
        and not dpnp_to_strict_working
    ):
        pytest.skip()

    if estimator.endswith("R"):
        X, y = make_regression(n_samples=20, n_features=5, random_state=123)
    else:
        X, y = make_classification(
            n_samples=20,
            n_features=5,
            n_clusters_per_class=1,
            n_classes=n_classes,
            random_state=123,
        )

    xp_in, _, device_in = get_namespace_and_device(array_input_like)
    X_in = move_to(X, xp=xp_in, device=device_in)
    y_in = move_to(y, xp=xp_in, device=device_in)

    xp_move, _, device_move = get_namespace_and_device(array_move_like)
    X_move = move_to(X, xp=xp_move, device=device_move)

    model = getattr(svm, estimator)(kernel=kernel).fit(X_in, y_in)
    pred_orig = model.predict(X_in)

    model_moved = move_estimator_to(model, xp_move, device_move)

    # These are defined as '@property' in scikit-learn, cannot be guaranteed
    # to end up in the correct namespace.
    attr_skip_check = ["probA_", "probB_"]
    assert_public_attributes_are_in_namespace(
        model, xp_in, device_in, attrs_skip=attr_skip_check
    )

    if move_is_gpu and (
        estimator.endswith("R") or n_classes > 2 or estimator.startswith("Nu")
    ):
        assert_same_attributes(
            model_moved, model, attrs_skip=["_onedal_estimator", "coef_"]
        )
        # Moving should not error out, but the result won't always be usable
        return
    else:
        assert_same_attributes(model_moved, model)

    assert_public_attributes_are_in_namespace(
        model_moved, xp_move, device_move, attrs_skip=attr_skip_check
    )

    pred_moved = model_moved.predict(X_move)
    assert_same_namespace(pred_orig, array_input_like)
    assert_same_namespace(pred_moved, array_move_like)
    np.testing.assert_allclose(_as_numpy(pred_moved), _as_numpy(pred_orig), atol=1e-6)

    pred_orig_after_move = model.predict(X_in)
    assert_same_namespace(pred_orig_after_move, array_input_like)
    np.testing.assert_allclose(
        _as_numpy(pred_orig_after_move), _as_numpy(pred_orig), atol=1e-6
    )
