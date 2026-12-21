# ===============================================================================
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
# ===============================================================================

import warnings
from functools import partial

import numpy as np
from scipy.sparse import issparse
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression as _sklearn_LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.utils._array_api import get_namespace
from sklearn.utils._metadata_requests import _raise_for_params, _routing_enabled
from sklearn.utils.metadata_routing import process_routing
from sklearn.utils.multiclass import type_of_target
from sklearn.utils.validation import _num_samples, check_is_fitted

from daal4py.sklearn._n_jobs_support import control_n_jobs
from daal4py.sklearn._utils import (
    check_is_array_api,
    is_sparse,
    sklearn_check_version,
)
from daal4py.sklearn.linear_model.logistic_path import daal4py_fit, daal4py_predict
from onedal.linear_model import LogisticRegression as onedal_LogisticRegression
from onedal.utils import _sycl_queue_manager as QM

from .._device_offload import dispatch, wrap_output_data
from .._utils import PatchingConditionsChain
from ..base import oneDALEstimator
from ..utils._array_api import (
    _NUMPY_FITTED_ATTRS,
    base_move_estimator_to,
    enable_array_api,
)
from ..utils.validation import validate_data

if sklearn_check_version("1.9"):
    from sklearn.utils._array_api import (
        check_same_namespace,
        get_namespace_and_device,
        move_to,
    )


@enable_array_api
@control_n_jobs(
    decorated_methods=[
        "fit",
        "predict",
        "predict_proba",
        "predict_log_proba",
        "score",
    ]
)
class LogisticRegression(oneDALEstimator, _sklearn_LogisticRegression):
    __doc__ = _sklearn_LogisticRegression.__doc__

    _parameter_constraints: dict = {**_sklearn_LogisticRegression._parameter_constraints}

    if sklearn_check_version("1.10"):

        def __init__(
            self,
            *,
            alpha=1.0,
            C="deprecated",
            l1_ratio=0.0,
            dual="deprecated",
            tol=1e-4,
            fit_intercept=True,
            intercept_scaling="deprecated",
            class_weight=None,
            random_state=None,
            solver="auto",
            max_iter=100,
            verbose=0,
            warm_start=False,
        ):
            super().__init__(
                alpha=alpha,
                C=C,
                l1_ratio=l1_ratio,
                dual=dual,
                tol=tol,
                fit_intercept=fit_intercept,
                intercept_scaling=intercept_scaling,
                class_weight=class_weight,
                random_state=random_state,
                solver=solver,
                max_iter=max_iter,
                verbose=verbose,
                warm_start=warm_start,
            )

    elif sklearn_check_version("1.8"):

        def __init__(
            self,
            penalty="deprecated",
            *,
            C=1.0,
            l1_ratio=0.0,
            dual=False,
            tol=1e-4,
            fit_intercept=True,
            intercept_scaling=1,
            class_weight=None,
            random_state=None,
            solver="lbfgs",
            max_iter=100,
            verbose=0,
            warm_start=False,
            n_jobs=None,
        ):
            super().__init__(
                penalty=penalty,
                dual=dual,
                tol=tol,
                C=C,
                fit_intercept=fit_intercept,
                intercept_scaling=intercept_scaling,
                class_weight=class_weight,
                random_state=random_state,
                solver=solver,
                max_iter=max_iter,
                verbose=verbose,
                warm_start=warm_start,
                n_jobs=n_jobs,
                l1_ratio=l1_ratio,
            )

    else:

        def __init__(
            self,
            penalty="l2",
            *,
            dual=False,
            tol=1e-4,
            C=1.0,
            fit_intercept=True,
            intercept_scaling=1,
            class_weight=None,
            random_state=None,
            solver="lbfgs",
            max_iter=100,
            multi_class="deprecated",
            verbose=0,
            warm_start=False,
            n_jobs=None,
            l1_ratio=None,
        ):
            super().__init__(
                penalty=penalty,
                dual=dual,
                tol=tol,
                C=C,
                fit_intercept=fit_intercept,
                intercept_scaling=intercept_scaling,
                class_weight=class_weight,
                random_state=random_state,
                solver=solver,
                max_iter=max_iter,
                multi_class=multi_class,
                verbose=verbose,
                warm_start=warm_start,
                n_jobs=n_jobs,
                l1_ratio=l1_ratio,
            )

    _onedal_LogisticRegression = staticmethod(onedal_LogisticRegression)
    _onedal_cpu_fit = daal4py_fit

    def _onedal_gpu_save_attributes(self):
        assert hasattr(self, "_onedal_estimator")
        self.coef_ = self._onedal_estimator.coef_
        self.intercept_ = self._onedal_estimator.intercept_
        self.n_features_in_ = self._onedal_estimator.n_features_in_
        xp, is_array_api = get_namespace(self.coef_)

        # Note that here additional transfer from CPU to GPU happens, however it is required for conformance with sklearn API
        if is_array_api:
            self.n_iter_ = xp.asarray(
                self._onedal_estimator.n_iter_,
                device=getattr(self.coef_, "device", None),
                dtype=xp.int32,
            )
        else:
            self.n_iter_ = xp.asarray(
                self._onedal_estimator.n_iter_,
                dtype=xp.int32,
            )

    if sklearn_check_version("1.10"):

        def fit(self, X, y, sample_weight=None, **params):
            self._validate_params()

            if hasattr(self, "_onedal_estimator"):
                del self._onedal_estimator
            # Bound to the branches so param names can't clash with dispatch's.
            dispatch(
                self,
                "fit",
                {
                    "onedal": partial(self.__class__._onedal_fit, fit_params=params),
                    "sklearn": partial(_sklearn_LogisticRegression.fit, **params),
                },
                X,
                y,
                sample_weight,
            )
            if sklearn_check_version("1.11") and (
                "LogisticRegression" in _NUMPY_FITTED_ATTRS
            ):
                self._move_attributes_to_numpy()
            return self

    else:

        def fit(self, X, y, sample_weight=None):
            self._validate_params()

            if hasattr(self, "_onedal_estimator"):
                del self._onedal_estimator
            dispatch(
                self,
                "fit",
                {
                    "onedal": self.__class__._onedal_fit,
                    "sklearn": _sklearn_LogisticRegression.fit,
                },
                X,
                y,
                sample_weight,
            )
            return self

    @wrap_output_data
    def predict(self, X):
        check_is_fitted(self)
        return dispatch(
            self,
            "predict",
            {
                "onedal": self.__class__._onedal_predict,
                "sklearn": _sklearn_LogisticRegression.predict,
            },
            X,
        )

    @wrap_output_data
    def predict_proba(self, X):
        check_is_fitted(self)
        return dispatch(
            self,
            "predict_proba",
            {
                "onedal": self.__class__._onedal_predict_proba,
                "sklearn": _sklearn_LogisticRegression.predict_proba,
            },
            X,
        )

    @wrap_output_data
    def predict_log_proba(self, X):
        check_is_fitted(self)
        return dispatch(
            self,
            "predict_log_proba",
            {
                "onedal": self.__class__._onedal_predict_log_proba,
                "sklearn": _sklearn_LogisticRegression.predict_log_proba,
            },
            X,
        )

    @wrap_output_data
    def decision_function(self, X):
        check_is_fitted(self)
        return dispatch(
            self,
            "decision_function",
            {
                "onedal": self.__class__._onedal_decision_function,
                "sklearn": _sklearn_LogisticRegression.decision_function,
            },
            X,
        )

    @wrap_output_data
    def score(self, X, y, sample_weight=None):
        check_is_fitted(self)
        return dispatch(
            self,
            "score",
            {
                "onedal": self.__class__._onedal_score,
                "sklearn": _sklearn_LogisticRegression.score,
            },
            X,
            y,
            sample_weight=sample_weight,
        )

    def _onedal_score(self, X, y, sample_weight=None, queue=None):
        return accuracy_score(
            y, self._onedal_predict(X, queue=queue), sample_weight=sample_weight
        )

    def _onedal_gpu_fit_supported(self, method_name, *data):
        assert method_name == "fit"
        assert len(data) == 3
        X, y, sample_weight = data
        xp_y, is_array_api_compliant_y = get_namespace(y)
        class_name = self.__class__.__name__
        patching_status = PatchingConditionsChain(
            f"sklearn.linear_model.{class_name}.fit"
        )

        target_type = type_of_target(y, input_name="y")
        patching_status.and_conditions(
            [
                (
                    sklearn_check_version("1.10")
                    or self.penalty
                    in (["l2", "deprecated"] if sklearn_check_version("1.8") else ["l2"]),
                    "Only l2 penalty is supported.",
                ),
                (self.dual in (False, "deprecated"), "dual=True is not supported."),
                (
                    self.intercept_scaling in (1, "deprecated"),
                    "Intercept scaling is not supported.",
                ),
                (self.class_weight is None, "Class weight is not supported"),
                (self.solver == "newton-cg", "Only newton-cg solver is supported."),
                (self.warm_start == False, "Warm start is not supported."),
                (
                    sklearn_check_version("1.8") or self.multi_class != "multinomial",
                    "multi_class='multinomial is not supported.",
                ),
                (
                    not self.l1_ratio,
                    "l1 penalty is not supported.",
                ),
                (sample_weight is None, "Sample weight is not supported."),
                (
                    target_type == "binary",
                    "Only binary classification is supported",
                ),
                (
                    (
                        xp_y.unique_values(y)
                        if is_array_api_compliant_y
                        else xp_y.unique(xp_y.asarray(y))
                    ).shape[0]
                    == 2,
                    "Number of classes must be equal to 2.",
                ),
            ]
        )

        return patching_status

    # Note: some of these methods are implemented in pure-Python using
    # array API. They were introduced in order to provide GPU support
    # for methods that oneDAL didn't offer, but since the time they were
    # introduced, scikit-learn has added array API support and these
    # replacements are not needed anymore.
    def _onedal_gpu_predict_supported(self, method_name, *data):
        assert method_name in [
            "predict",
            "predict_proba",
            "predict_log_proba",
            "decision_function",
            "score",
        ]

        class_name = self.__class__.__name__
        patching_status = PatchingConditionsChain(
            f"sklearn.linear_model.{class_name}.{method_name}"
        )
        n_samples = _num_samples(data[0])
        patching_status.and_conditions(
            [
                (n_samples > 0, "Number of samples is less than 1."),
                (
                    method_name != "decision_function"
                    or (not any([is_sparse(i) for i in data])),
                    "Sparse input is not supported.",
                ),
                (
                    self.classes_.shape[0] == 2,
                    "Predictions supported only for binary models",
                ),
                (
                    not issparse(self.coef_),
                    "Predicting on sparse coefficients is not supported.",
                ),
            ]
        )

        return patching_status

    def _onedal_gpu_supported(self, method_name, *data):
        if method_name == "fit":
            return self._onedal_gpu_fit_supported(method_name, *data)
        if method_name in [
            "predict",
            "predict_proba",
            "predict_log_proba",
            "decision_function",
            "score",
        ]:
            return self._onedal_gpu_predict_supported(method_name, *data)
        raise RuntimeError(f"Unknown method {method_name} in {self.__class__.__name__}")

    def _onedal_cpu_supported(self, method_name, *data):
        class_name = self.__class__.__name__

        patching_status = PatchingConditionsChain(
            f"sklearn.linear_model.{class_name}.{method_name}",
        )
        patching_status.and_conditions(
            [
                (
                    not check_is_array_api(data[0]),
                    "Array API inputs not supported.",
                )
            ]
        )
        return patching_status

    def _onedal_gpu_initialize_estimator(self, override_solver: bool = False):
        # We need to override solver in case the model is only used for inference, since newton-cg is the only supported solver for GPU
        # For example, if we trained model with lbfgs solver (with fall back to stock sklearn) and we want to run the inference on GPU using sklearnex code
        C = self.C
        # oneDAL is parametrized by C; sklearn>=1.10 defaults to alpha=1/C instead
        if C == "deprecated":
            C = 1.0 / self.alpha if self.alpha else np.inf
        onedal_params = {
            "tol": self.tol,
            "C": C,
            "fit_intercept": self.fit_intercept,
            "solver": self.solver if not override_solver else "newton-cg",
            "max_iter": self.max_iter,
        }
        self._onedal_estimator = self._onedal_LogisticRegression(**onedal_params)

    def _onedal_gpu_initialize_from_coefs(self) -> None:
        xp, _ = get_namespace(self.coef_)
        self._onedal_gpu_initialize_estimator(override_solver=True)
        self._onedal_estimator._create_model(self.coef_, self.intercept_, xp)

    def _onedal_fit(self, X, y, sample_weight=None, queue=None, fit_params=None):
        if queue is None or queue.sycl_device.is_cpu:
            # TODO add array-api support for CPU
            return self._onedal_cpu_fit(X, y, sample_weight, **(fit_params or {}))
        assert sample_weight is None
        # Mirrors sklearn's fit checks, which the GPU path bypasses
        if sklearn_check_version("1.10"):
            fit_params = fit_params or {}
            _raise_for_params(fit_params, self, "fit")
            if _routing_enabled():
                # Only validates the params; callbacks aren't used on GPU.
                process_routing(self, "fit", **fit_params)
            if self.C != "deprecated":
                if self.alpha != 1.0:
                    raise ValueError(
                        "You must set either 'alpha' or the deprecated 'C', but not both."
                    )
                warnings.warn(
                    "'C' was deprecated in version 1.10 and will be removed in 1.14. "
                    "Use alpha instead. "
                    "Note that setting the new parameter alpha=1/C gives the same "
                    "results as the old C. "
                    "You can avoid this warning by setting alpha and leaving C to "
                    "its default.",
                    FutureWarning,
                )
            if self.intercept_scaling != "deprecated":
                warnings.warn(
                    "The parameter 'intercept_scaling' was deprecated in version 1.10 "
                    "and will be removed in 1.12.",
                    FutureWarning,
                )
            if self.dual != "deprecated":
                warnings.warn(
                    "The parameter 'dual' was deprecated in version 1.10 and will "
                    "be removed in 1.12.",
                    FutureWarning,
                )
        xp, is_array_api = get_namespace(X)
        xp_y, is_array_api_compliant_y = get_namespace(y)

        X, y = validate_data(
            self,
            X,
            y,
            accept_sparse="csr",
            accept_large_sparse=True,
            dtype=[xp.float64, xp.float32],
        )

        self.classes_ = (
            xp_y.unique_values(y)
            if is_array_api_compliant_y
            else xp_y.unique(xp_y.asarray(y))
        )

        # Only binary labels are supported, we don't need to use LabelEncoder
        if is_array_api:
            y_bin = xp.asarray(
                y == self.classes_[1],
                dtype=xp.int32,
                device=getattr(X, "device", None),
            )
        else:
            y_bin = xp.asarray(y == self.classes_[1], dtype=xp.int32)

        self._onedal_gpu_initialize_estimator()
        self._onedal_estimator.fit(X, y_bin, queue=queue)
        self._onedal_gpu_save_attributes()
        if sklearn_check_version("1.10"):
            self.solver_ = "newton-cg"

        if self._onedal_estimator.n_iter_[0] >= self.max_iter:
            warnings.warn(
                "newton-cg failed to converge. Increase the number of iterations.",
                ConvergenceWarning,
            )

    def _move_attributes_to_numpy(self) -> None:
        # Note: this avoids directly using 'move_to(.., xp=np, device="cpu")
        # in order to be compatible with older NumPy versions. The namespace
        # obtained here is wrapped by array_api_compat.
        arr_np = np.empty(0)
        xp_np, _, device_np = get_namespace_and_device(arr_np)
        for attr in ["coef_", "intercept_", "classes_", "n_iter_"]:
            arr = getattr(self, attr)
            if not isinstance(arr, np.ndarray):
                setattr(self, attr, move_to(arr, xp=xp_np, device=device_np))
        if hasattr(self, "_onedal_estimator"):
            del self._onedal_estimator

    # This should only be called when 'X' is on CPU
    def _error_out_on_incompatible_devices(self, X, method_name: str) -> None:
        # This can happen when fitting on GPU and then passing a CPU array to predict
        if not isinstance(self.coef_, np.ndarray) and not issparse(self.coef_):
            if sklearn_check_version("1.11"):
                if "LogisticRegression" not in _NUMPY_FITTED_ATTRS:
                    check_same_namespace(X, self, attribute="coef_", method=method_name)
            elif sklearn_check_version("1.9"):
                check_same_namespace(X, self, attribute="coef_", method=method_name)
            else:
                raise ValueError("Attempting to predict on incompatible device")

    def _onedal_predict(self, X, queue=None):
        if queue is None or queue.sycl_device.is_cpu:
            self._error_out_on_incompatible_devices(X, "predict")

            if isinstance(self.coef_, np.ndarray):
                return daal4py_predict(self, X, "computeClassLabels")
            else:
                return super().predict(X)

        if sklearn_check_version("1.9"):
            xp_y, _, device_y = get_namespace_and_device(self.classes_)
        else:
            xp_y, _ = get_namespace(self.classes_)

        if sklearn_check_version("1.11"):
            xp, _, device = get_namespace_and_device(X)
        else:
            xp, _ = get_namespace(X)
        X = validate_data(
            self,
            X,
            reset=False,
            accept_sparse="csr",
            accept_large_sparse=True,
            dtype=[xp.float64, xp.float32],
        )

        if sklearn_check_version("1.11"):
            if "LogisticRegression" not in _NUMPY_FITTED_ATTRS:
                check_same_namespace(X, self, attribute="coef_", method="predict")
        elif sklearn_check_version("1.9"):
            check_same_namespace(X, self, attribute="coef_", method="predict")

        if not hasattr(self, "_onedal_estimator"):
            self._onedal_gpu_initialize_from_coefs()

        # res will be the same datatype as self.classes_
        res = self._onedal_estimator.predict(X, queue=queue, classes=self.classes_)

        # We need this step for case where custom labels were used, e.g. np.array(['a', 'b'])
        if sklearn_check_version("1.9"):
            res = move_to(res, xp=xp_y, device=device_y)
        y = xp_y.take(self.classes_, xp_y.reshape(res, (-1,)), axis=0)

        if (
            sklearn_check_version("1.11")
            and ("LogisticRegression" in _NUMPY_FITTED_ATTRS)
            and isinstance(y, np.ndarray)
            and (np.issubdtype(y.dtype, np.number) or np.issubdtype(y.dtype, np.bool_))
        ):
            y = move_to(y, xp=xp, device=device)

        return y

    def _onedal_predict_proba(self, X, queue=None, *, method_name="predict_proba"):
        if queue is None or queue.sycl_device.is_cpu:
            self._error_out_on_incompatible_devices(X, "predict_proba")
            if isinstance(self.coef_, np.ndarray):
                return daal4py_predict(self, X, "computeClassProbabilities")
            else:
                return super().predict_proba(X)

        xp, _ = get_namespace(X)
        X = validate_data(
            self,
            X,
            reset=False,
            accept_sparse="csr",
            accept_large_sparse=True,
            dtype=[xp.float64, xp.float32],
        )

        if sklearn_check_version("1.11"):
            if "LogisticRegression" not in _NUMPY_FITTED_ATTRS:
                check_same_namespace(X, self, attribute="coef_", method=method_name)
        elif sklearn_check_version("1.9"):
            check_same_namespace(X, self, attribute="coef_", method=method_name)

        if not hasattr(self, "_onedal_estimator"):
            self._onedal_gpu_initialize_from_coefs()
        res = self._onedal_estimator.predict_proba(X, queue=queue)
        y = xp.reshape(res, (-1,))
        return xp.stack([1 - y, y], axis=1)

    # Note: it might at first glance appear that defining these methods is not
    # necessary since scikit-learn's also support array API, but the sklearnex
    # dispatcher will look at the tag for array API support in scikit-learn in
    # order to decide whether to move the data before passing it to scikit-learn
    # or not, and scikit-learn will not signal array API support for this class
    # if the current parameter set for solver is unsupported on their side.
    # Hence, these methods still need to be implemented, even though they just
    # manipulate python objects the same way scikit-learn would do. Note that
    # this class should not override the tag for array API support in scikit-learn,
    # because array API support here is limited to GPU only, which could
    # lead to issues when scikit-learn's code paths look at that tag.
    def _onedal_predict_log_proba(self, X, queue=None):
        if queue is None or queue.sycl_device.is_cpu:
            self._error_out_on_incompatible_devices(X, "predict_log_proba")
            if sklearn_check_version("1.11"):
                if isinstance(self.coef_, np.ndarray):
                    return daal4py_predict(self, X, "computeClassLogProbabilities")
                else:
                    return super().predict_log_proba(X)
            else:
                return daal4py_predict(self, X, "computeClassLogProbabilities")
        if sklearn_check_version("1.11"):
            return super().predict_log_proba(X)

        y_proba = self._onedal_predict_proba(X, queue, method_name="predict_log_proba")
        xp, _ = get_namespace(X)

        if y_proba.dtype == xp.float32:
            min_prob = 1e-7
            max_prob = 1.0 - 1e-7
        else:
            min_prob = 1e-15
            max_prob = 1.0 - 1e-15

        y_proba = xp.clip(y_proba, min_prob, max_prob)
        return xp.log(y_proba)

    def _onedal_decision_function(self, X, queue=None):
        if sklearn_check_version("1.11"):
            return super().decision_function(X)
        if queue is None or queue.sycl_device.is_cpu:
            self._error_out_on_incompatible_devices(X, "decision_function")
            return super().decision_function(X)

        xp, _ = get_namespace(X)
        X = validate_data(
            self,
            X,
            reset=False,
            accept_sparse="csr",
            accept_large_sparse=True,
            dtype=[xp.float64, xp.float32],
        )

        if sklearn_check_version("1.9"):
            check_same_namespace(X, self, attribute="coef_", method="decision_function")

        raw = xp.matmul(X, xp.reshape(self.coef_, (-1,)))
        if self.fit_intercept:
            raw += self.intercept_
        return raw

    def __sklearn_array_api_convert__(self, converter):
        out, is_fitted, is_supported_device = base_move_estimator_to(
            self, converter, ["_onedal_estimator"], "coef_"
        )
        if not is_fitted or not is_supported_device:
            return out
        with QM.manage_global_queue(None, out.coef_) as queue:
            is_gpu = queue is not None and not queue.sycl_device.is_cpu
        if is_gpu:
            out._onedal_gpu_initialize_from_coefs()
        return out

    fit.__doc__ = _sklearn_LogisticRegression.fit.__doc__
    predict.__doc__ = _sklearn_LogisticRegression.predict.__doc__
    predict_proba.__doc__ = _sklearn_LogisticRegression.predict_proba.__doc__
    predict_log_proba.__doc__ = _sklearn_LogisticRegression.predict_log_proba.__doc__
    decision_function.__doc__ = _sklearn_LogisticRegression.decision_function.__doc__
    score.__doc__ = _sklearn_LogisticRegression.score.__doc__
