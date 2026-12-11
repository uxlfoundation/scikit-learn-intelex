# ==============================================================================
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
# ==============================================================================

from abc import ABC, abstractmethod
from math import sqrt

import numpy as np
from scipy import sparse as sp

from daal4py.sklearn._utils import is_sparse

from .. import onedal_check_version
from .._device_offload import supports_queue
from ..common._backend import bind_default_backend
from ..common._estimator_checks import _check_is_fitted
from ..datatypes import from_table, to_table
from ..utils.validation import _is_csr

_csr_array = sp.csr_array if hasattr(sp, "csr_array") else sp.csr_matrix


class BaseSVM(ABC):

    def __init__(
        self,
        C,  # Depending on the child class, C, nu, and/or epsilon are not used
        nu,
        epsilon,
        kernel="rbf",
        *,
        degree=3,
        gamma=None,
        coef0=0.0,
        tol=1e-3,
        shrinking=True,
        cache_size=200.0,
        max_iter=-1,
        tau=1e-12,
        algorithm="thunder",
    ):
        self.C = C
        self.nu = nu
        self.epsilon = epsilon
        self.kernel = kernel
        self.degree = degree
        self.coef0 = coef0
        self.gamma = gamma
        self.tol = tol
        self.shrinking = shrinking
        self.cache_size = cache_size
        self.max_iter = max_iter
        self.tau = tau
        self.algorithm = algorithm
        self._onedal_model = None

    @abstractmethod
    def train(self, *args, **kwargs): ...

    @abstractmethod
    def infer(self, *args, **kwargs): ...

    def _get_onedal_params(self, X):
        max_iter = 10000 if self.max_iter == -1 else self.max_iter
        # if gamma is not given as a value, use sklearn's "auto"
        gamma = 1 / X.shape[1] if self.gamma is None else self.gamma
        return {
            "fptype": X.dtype,
            "c": self.C,
            "nu": self.nu,
            "epsilon": self.epsilon,
            "kernel": self.kernel,
            "degree": self.degree,
            "shift": self.coef0 if self.kernel != "linear" else 0.0,
            "scale": gamma if self.kernel != "linear" else 1.0,
            "sigma": sqrt(0.5 / gamma) if self.kernel != "linear" else 1.0,
            "accuracy_threshold": self.tol,
            "shrinking": self.shrinking,
            "cache_size": self.cache_size,
            "max_iteration_count": int(max_iter),
            "tau": self.tau,
            "method": self.algorithm,
            "class_count": self.class_count_,
        }

    @supports_queue
    def fit(self, X, y, sample_weight=None, class_count=0, queue=None):
        # oneDAL expects that the user has a priori knowledge of the y data
        # and has placed them in a oneDAL-acceptable format, most important
        # for this is the number of classes.
        self.class_count_ = class_count

        data = (X, y) if sample_weight is None else (X, y, sample_weight)

        self._sparse = is_sparse(X)

        data_t = to_table(*data, queue=queue)
        params = self._get_onedal_params(data_t[0])
        result = self.train(params, *data_t)

        if self._sparse:
            # Note: the coefficients from oneDAL come as dense, but
            # scikit-learn stores them as sparse, hence the conversion
            self.dual_coef_ = _csr_array(from_table(result.coeffs).T)
            if result.support_vectors.shape[0]:
                self.support_vectors_ = _csr_array(
                    from_table(result.support_vectors),
                    shape=(
                        result.support_vectors.shape[0],
                        result.support_vectors.shape[1],
                    ),
                )
            else:
                # In this case, oneDAL might either error out or output a
                # matrix with shape (0,0). If this changes in the future
                # once empty support vectors are handled better, this
                # condition can be removed
                self.support_vectors_ = _csr_array(np.empty((0, X.shape[1])))
        else:
            self.dual_coef_ = from_table(result.coeffs, like=X).T
            self.support_vectors_ = from_table(result.support_vectors, like=X)

        bias = from_table(result.biases, like=X)
        # use indexing tricks to also handle 2-d empty array-like objects
        self.intercept_ = bias[:, 0] if bias.shape[0] else bias[bias != bias]

        support = from_table(result.support_indices, like=X)
        self.support_ = support[:, 0] if support.shape[0] else support[support != support]

        if hasattr(result, "iteration_counts") and result.iteration_counts.shape[0]:
            self.n_iter_ = from_table(result.iteration_counts, like=X)
        else:
            max_iter = 10000 if self.max_iter == -1 else self.max_iter
            self.n_iter_ = max(1, max_iter)

        # Not applicable to regressors, nor binary classifiers, nor oneDAL<2026.3
        self.n_support_per_class_ = getattr(result.model, "n_support_per_class", None)
        if self.n_support_per_class_ is not None:
            if self.n_support_per_class_.shape[0]:
                self.n_support_per_class_ = from_table(self.n_support_per_class_, like=X)
            else:
                # Note: conversion through 'from_table' would fail when there are
                # zero rows in the data. Due to design rules, it's not possible to
                # use the 'xp' namespace at this point to generate an empty array,
                # as it is obtained through scikit-learn utils that are not supposed
                # to be imported within the onedal module. Hence, this scenario later
                # on requires post-processing.
                self.n_support_per_class_ = None

        self._onedal_model = result.model
        return self

    def _create_model(self, support_vectors_, dual_coef_, intercept_, n_support_=None):
        m = self.model()

        self._sparse = is_sparse(support_vectors_)
        self.support_vectors_ = support_vectors_
        self.dual_coef_ = dual_coef_
        self.intercept_ = intercept_
        self.class_count_ = dual_coef_.shape[0] + 1

        m.support_vectors = to_table(support_vectors_)
        m.biases = to_table(intercept_)
        if sp.issparse(dual_coef_):
            m.coeffs = to_table(dual_coef_.T.toarray())
        else:
            m.coeffs = to_table(dual_coef_.T)
        if n_support_ is not None and onedal_check_version(2026, 3, 0):
            m.class_count = self.class_count_
            if self.class_count_ > 2:
                self.n_support_per_class_ = n_support_
                m.n_support_per_class = to_table(self.n_support_per_class_)
            else:
                self.n_support_per_class_ = None

        self._onedal_model = m

    @supports_queue
    def _infer(self, X, queue=None):
        _check_is_fitted(self)

        if self._sparse:
            if not _is_csr(X):
                X = _csr_array(X)
            else:
                X.sort_indices()

        X = to_table(X, queue=queue)

        if self._onedal_model is None:
            self._create_model(
                self.support_vectors_,
                self.dual_coef_,
                self.intercept_,
                getattr(self, "n_support_per_class_", None),
            )

        params = self._get_onedal_params(X)
        return self.infer(params, self._onedal_model, X)

    def predict(self, X, queue=None):
        return from_table(self._infer(X, queue=queue).responses, like=X)[:, 0]


class SVR(BaseSVM):

    def __init__(
        self,
        C=1.0,
        nu=None,  # not used
        epsilon=0.1,
        kernel="rbf",
        *,
        degree=3,
        gamma=None,
        coef0=0.0,
        tol=1e-3,
        shrinking=True,
        cache_size=200.0,
        max_iter=-1,
        tau=1e-12,
        algorithm="thunder",
    ):

        super().__init__(
            C=C,
            nu=nu,
            epsilon=epsilon,
            kernel=kernel,
            degree=degree,
            gamma=gamma,
            coef0=coef0,
            tol=tol,
            shrinking=shrinking,
            cache_size=cache_size,
            max_iter=max_iter,
            tau=tau,
            algorithm=algorithm,
        )

    @bind_default_backend("svm.regression")
    def train(self, *args, **kwargs): ...

    @bind_default_backend("svm.regression")
    def infer(self, *args, **kwargs): ...

    @bind_default_backend("svm.regression")
    def model(self): ...

    def _get_onedal_params(self, X):
        params = super()._get_onedal_params(X)
        # The nu parameter is not set
        params.pop("nu")
        return params


class SVC(BaseSVM):

    def __init__(
        self,
        C=1.0,
        nu=None,  # not used
        epsilon=None,  # not used
        kernel="rbf",
        *,
        degree=3,
        gamma=None,
        coef0=0.0,
        tol=1e-3,
        shrinking=True,
        cache_size=200.0,
        max_iter=-1,
        tau=1e-12,
        algorithm="thunder",
    ):
        super().__init__(
            C=C,
            nu=nu,
            epsilon=epsilon,
            kernel=kernel,
            degree=degree,
            gamma=gamma,
            coef0=coef0,
            tol=tol,
            shrinking=shrinking,
            cache_size=cache_size,
            max_iter=max_iter,
            tau=tau,
            algorithm=algorithm,
        )

    def _create_model(self, support_vectors_, dual_coef_, intercept_, support_) -> None:
        super()._create_model(support_vectors_, dual_coef_, intercept_, support_)
        self._onedal_model.first_class_response = 0
        self._onedal_model.second_class_response = 1

    def _get_onedal_params(self, X):
        params = super()._get_onedal_params(X)
        # The nu and epsilon parameter are not used
        params.pop("nu")
        params.pop("epsilon")
        return params

    @bind_default_backend("svm.classification")
    def train(self, *args, **kwargs): ...

    @bind_default_backend("svm.classification")
    def infer(self, *args, **kwargs): ...

    @bind_default_backend("svm.classification")
    def model(self): ...

    def decision_function(self, X, queue=None):
        return from_table(self._infer(X, queue=queue).decision_function, like=X)


class NuSVR(BaseSVM):

    def __init__(
        self,
        nu=0.5,
        C=1.0,
        epsilon=None,  # not used
        kernel="rbf",
        *,
        degree=3,
        gamma=None,
        coef0=0.0,
        tol=1e-3,
        shrinking=True,
        cache_size=200.0,
        max_iter=-1,
        tau=1e-12,
        algorithm="thunder",
    ):
        super().__init__(
            C=C,
            nu=nu,
            epsilon=epsilon,
            kernel=kernel,
            degree=degree,
            gamma=gamma,
            coef0=coef0,
            tol=tol,
            shrinking=shrinking,
            cache_size=cache_size,
            max_iter=max_iter,
            tau=tau,
            algorithm=algorithm,
        )

    def _get_onedal_params(self, X):
        params = super()._get_onedal_params(X)
        # The epsilon parameter is not used
        params.pop("epsilon")
        return params

    @bind_default_backend("svm.nu_regression")
    def train(self, *args, **kwargs): ...

    @bind_default_backend("svm.nu_regression")
    def infer(self, *args, **kwargs): ...

    @bind_default_backend("svm.nu_regression")
    def model(self): ...


class NuSVC(BaseSVM):

    def __init__(
        self,
        C=None,  # not used
        nu=0.5,
        epsilon=None,  # not used
        kernel="rbf",
        *,
        degree=3,
        gamma=None,
        coef0=0.0,
        tol=1e-3,
        shrinking=True,
        cache_size=200.0,
        max_iter=-1,
        tau=1e-12,
        algorithm="thunder",
    ):
        super().__init__(
            C=C,
            nu=nu,
            epsilon=epsilon,
            kernel=kernel,
            degree=degree,
            gamma=gamma,
            coef0=coef0,
            tol=tol,
            shrinking=shrinking,
            cache_size=cache_size,
            max_iter=max_iter,
            tau=tau,
            algorithm=algorithm,
        )

    def _create_model(self, support_vectors_, dual_coef_, intercept_, support_) -> None:
        super()._create_model(support_vectors_, dual_coef_, intercept_, support_)
        self._onedal_model.first_class_response = 0
        self._onedal_model.second_class_response = 1

    def _get_onedal_params(self, X):
        params = super()._get_onedal_params(X)
        # The C and epsilon parameters are not used
        params.pop("c")
        params.pop("epsilon")
        return params

    @bind_default_backend("svm.nu_classification")
    def train(self, *args, **kwargs): ...

    @bind_default_backend("svm.nu_classification")
    def infer(self, *args, **kwargs): ...

    @bind_default_backend("svm.nu_classification")
    def model(self): ...

    def decision_function(self, X, queue=None):
        return from_table(self._infer(X, queue=queue).decision_function, like=X)
