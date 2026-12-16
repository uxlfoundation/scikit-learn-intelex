# ==============================================================================
# Copyright 2014 Intel Corporation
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
import os

import numpy as np
import scipy.optimize as optimize
import sklearn.linear_model._logistic as logistic_module
from sklearn.linear_model._logistic import (
    _LOGISTIC_SOLVER_CONVERGENCE_MSG,
)
from sklearn.linear_model._logistic import (
    LogisticRegression as LogisticRegression_original,
)
from sklearn.linear_model._logistic import (
    LogisticRegressionCV as LogisticRegressionCV_original,
)
from sklearn.linear_model._logistic import _check_solver
from sklearn.utils import check_array, check_consistent_length, check_random_state
from sklearn.utils.optimize import _check_optimize_result, _newton_cg
from sklearn.utils.validation import check_is_fitted

import daal4py as d4p

from .._n_jobs_support import control_n_jobs
from .._utils import (
    PatchingConditionsChain,
    check_is_array_api,
    getFPType,
    is_sparse,
    sklearn_check_version,
)
from ..utils.validation import check_feature_names
from .logistic_loss import (
    _daal4py_cross_entropy_loss_extra_args,
    _daal4py_grad_,
    _daal4py_grad_hess_,
    _daal4py_logistic_loss_extra_args,
    _daal4py_loss_,
    _daal4py_loss_and_grad,
)

if sklearn_check_version("1.7.1"):
    from sklearn.utils.fixes import _get_additional_lbfgs_options_dict
else:
    import scipy

    from .._utils import _package_check_version

    # From https://github.com/scikit-learn/scikit-learn/blob/760edca5fb5cc3538b98ebc55171806e2a6e3e84/sklearn/utils/fixes.py#L408
    # This should be removed if SciPy>=1.15 becomes the minimum required at some point,
    # or if scikit-learn>=1.7.1 becomes the minimum supported version.
    def _get_additional_lbfgs_options_dict(k, v):
        if _package_check_version("1.15", scipy.__version__):
            return {}
        return {k: v}


from sklearn.linear_model._logistic import _logistic_regression_path as lr_path_original
from sklearn.preprocessing import LabelBinarizer, LabelEncoder


# This code is a patch for sklearn 1.8, which is related to https://github.com/scikit-learn/scikit-learn/pull/32073
# where the multi_class keyword is deprecated and this aspect is removed.
def _check_multi_class(multi_class, solver, n_classes):
    """Computes the multi class type, either "multinomial" or "ovr".
    For `n_classes` > 2 and a solver that supports it, returns "multinomial".
    For all other cases, in particular binary classification, return "ovr".
    """
    if multi_class == "auto":
        if solver in ("liblinear",):
            multi_class = "ovr"
        elif n_classes > 2:
            multi_class = "multinomial"
        else:
            multi_class = "ovr"
    if multi_class == "multinomial" and solver in ("liblinear",):
        raise ValueError("Solver %s does not support a multinomial backend." % solver)
    return multi_class


# Code adapted from sklearn.linear_model.logistic version 0.21
def logistic_regression_path_d4p(
    X,
    y,
    classes=None,
    pos_class=None,
    alphas=None,
    Cs=10,
    fit_intercept=True,
    max_iter=100,
    tol=1e-4,
    verbose=0,
    solver="lbfgs",
    coef=None,
    class_weight=None,
    dual=False,
    penalty="l2",
    intercept_scaling=1.0,
    multi_class="auto",
    random_state=None,
    check_input=True,
    max_squared_sum=None,
    sample_weight=None,
    l1_ratio=None,
    n_threads=1,
):

    # Comment 2025-08-04: this file might have dead code paths from unsupported solvers.
    # It appears to have initially been a copy-paste of scikit-learn with a few additions
    # for varying levels of offloading to oneDAL, but later on a check was added that
    # calls 'lr_path_original' early on when it won't end up offloading anything to oneDAL.
    # Some parts of the file have been selectively updated since the initial copy-paste
    # to reflect newer additions to sklearn, but they are not synch. The rest of the file
    # remains as it was before the early offload conditions, so some sections might have
    # become unreachable.

    # sklearn>=1.10 parametrizes the path by 'alphas' unless 'Cs' is given explicitly
    use_alpha = Cs is None
    if use_alpha:
        if isinstance(alphas, numbers.Integral):
            alphas = np.logspace(4, -4, alphas)
        reg_strengths = alphas
    else:
        if isinstance(Cs, numbers.Integral):
            Cs = np.logspace(-4, 4, Cs)
        reg_strengths = [1.0 / C for C in Cs]

    # sklearn>=1.10 resolves and validates the solver in 'fit' before calling the path
    if not sklearn_check_version("1.10"):
        solver = _check_solver(solver, penalty, dual)

    # Preprocessing.
    if check_input:
        X = check_array(
            X,
            accept_sparse=False,
            dtype=(
                [np.float64, np.float32] if sklearn_check_version("1.9") else np.float64
            ),
            accept_large_sparse=False,
        )
        y = check_array(y, ensure_2d=False, dtype=None)
        check_consistent_length(X, y)
    _, n_features = X.shape

    if classes is None:
        classes = np.unique(y)
    n_samples, n_features = X.shape
    n_classes = len(classes)
    is_binary = n_classes == 2
    random_state = check_random_state(random_state)

    multi_class = _check_multi_class(multi_class, solver, len(classes))

    # sklearn 1.10 passes 'y' already label-encoded to 0..n_classes-1, while
    # 'classes' stays the original labels, so both the positive class and the
    # encoder have to be expressed in encoded space rather than label space.
    y_classes = np.arange(n_classes) if sklearn_check_version("1.10") else classes

    if pos_class is None and multi_class != "multinomial":
        if classes.size > 2:
            raise ValueError("To fit OvR, use the pos_class argument")
        # np.unique(y) gives labels in sorted order.
        pos_class = y_classes[1]

    le = LabelEncoder().fit(y_classes)

    # Note: the LBFGS solver from SciPy will always cast the input to float64
    w0_dtype = X.dtype if solver != "lbfgs" else np.float64
    if sklearn_check_version("1.8"):
        if is_binary:
            y_bin = (y == pos_class).astype(X.dtype)
            w0 = np.zeros(n_features + 1, dtype=w0_dtype)
        else:
            Y_multi = le.transform(y).astype(X.dtype, copy=False)
            w0 = np.zeros((classes.size, n_features + 1), order="C", dtype=w0_dtype)
    else:
        # For doing a ovr, we need to mask the labels first. for the
        # multinomial case this is not necessary.
        if multi_class == "ovr":
            y_bin = (y == pos_class).astype(X.dtype)
            w0 = np.zeros(n_features + 1, dtype=w0_dtype)
        else:
            Y_multi = le.fit_transform(y).astype(X.dtype, copy=False)
            w0 = np.zeros((classes.size, n_features + 1), order="C", dtype=w0_dtype)

    # Adoption of https://github.com/scikit-learn/scikit-learn/pull/26721
    sw_sum = len(X)

    if coef is not None:
        if sklearn_check_version("1.8"):
            if is_binary:
                # Note: in sklearnex, the intercept is the first column
                if (
                    coef.ndim == 1 and coef.shape[0] == n_features + int(fit_intercept)
                ) or (
                    coef.ndim == 2
                    and coef.shape[0] == 1
                    and coef.shape[1] == n_features + int(fit_intercept)
                ):
                    w0[-coef.size :] = (
                        np.roll(coef, 1, -1) if coef.size != n_features else coef
                    )
                else:
                    msg = (
                        f"Initialization coef is of shape {coef.shape}, expected shape "
                        f"{n_features + int(fit_intercept)} or (1, {n_features + int(fit_intercept)})"
                    )
                    raise ValueError(msg)
            else:
                if (
                    coef.ndim == 2
                    and coef.shape[0] == n_classes
                    and coef.shape[1] == n_features + int(fit_intercept)
                ):
                    w0[:, -coef.shape[1] :] = (
                        np.roll(coef, 1, -1) if coef.shape[1] != n_features else coef
                    )
                else:
                    msg = (
                        f"Initialization coef is of shape {coef.shape}, expected shape "
                        f"{w0.shape}"
                    )
                    raise ValueError(msg)
        else:
            # it must work both giving the bias term and not
            if multi_class == "ovr":
                if coef.size not in (n_features, w0.size):
                    raise ValueError(
                        "Initialization coef is of shape %d, expected shape "
                        "%d or %d" % (coef.size, n_features, w0.size)
                    )
                w0[-coef.size :] = (
                    np.roll(coef, 1, -1) if coef.size != n_features else coef
                )
            else:
                # For binary problems coef.shape[0] should be 1, otherwise it
                # should be classes.size.
                n_classes = classes.size
                if n_classes == 2:
                    n_classes = 1

                if coef.shape[0] != n_classes or coef.shape[1] not in (
                    n_features,
                    n_features + 1,
                ):
                    raise ValueError(
                        "Initialization coef is of shape (%d, %d), expected "
                        "shape (%d, %d) or (%d, %d)"
                        % (
                            coef.shape[0],
                            coef.shape[1],
                            classes.size,
                            n_features,
                            classes.size,
                            n_features + 1,
                        )
                    )

                w0[:, -coef.shape[1] :] = (
                    np.roll(coef, 1, -1) if coef.shape[1] != n_features else coef
                )

    C_daal_multiplier = 1

    if multi_class == "multinomial":
        # fmin_l_bfgs_b and newton-cg accepts only ravelled parameters.
        if classes.size == 2:
            w0 = w0[-1:, :]
        w0 = w0.ravel(order="C")
        target = Y_multi

        # Note: scikit-learn does a theoretically incorrect procedure when using
        # multi_class='multinomial' with two classes. This converts the problem
        # into an equivalent problem for binary logistic regression.
        if solver == "lbfgs":
            if classes.size == 2:
                C_daal_multiplier = 2
                w0 *= 2
                daal_extra_args_func = _daal4py_logistic_loss_extra_args
            else:
                daal_extra_args_func = _daal4py_cross_entropy_loss_extra_args
            func = _daal4py_loss_and_grad

        elif solver == "newton-cg":
            if classes.size == 2:
                C_daal_multiplier = 2
                w0 *= 2
                daal_extra_args_func = _daal4py_logistic_loss_extra_args
            else:
                daal_extra_args_func = _daal4py_cross_entropy_loss_extra_args
            func = _daal4py_loss_
            grad = _daal4py_grad_
            hess = _daal4py_grad_hess_
    else:
        target = y_bin
        if solver == "lbfgs":
            func = _daal4py_loss_and_grad
            daal_extra_args_func = _daal4py_logistic_loss_extra_args
        elif solver == "newton-cg":
            daal_extra_args_func = _daal4py_logistic_loss_extra_args
            func = _daal4py_loss_
            grad = _daal4py_grad_
            hess = _daal4py_grad_hess_

    coefs = list()
    n_iter = np.zeros(len(reg_strengths), dtype=np.int32)
    for i, reg_strength in enumerate(reg_strengths):
        if solver == "lbfgs":
            extra_args = daal_extra_args_func(
                classes.size,
                w0,
                X,
                target,
                0.0,
                reg_strength / (2 * C_daal_multiplier * sw_sum),
                fit_intercept,
                value=True,
                gradient=True,
                hessian=False,
            )

            iprint = [-1, 50, 1, 100, 101][
                np.searchsorted(np.array([0, 1, 2, 3]), verbose)
            ]
            # Note: this uses more correction pairs than the implementation in scikit-learn,
            # which means better approximation of the Hessian at the expense of slower updates.
            # This is beneficial for high-dimensional convex problems without bound constraints
            # like the logistic regression being fitted here. For larger problems with sparse
            # data (currently not supported), it might benefit from increasing the number further.
            opt_res = optimize.minimize(
                func,
                w0,
                method="L-BFGS-B",
                jac=True,
                args=extra_args,
                options={
                    "maxiter": max_iter,
                    "maxcor": 50,
                    "maxls": 50,
                    "gtol": tol,
                    "ftol": 64 * np.finfo(float).eps,
                    **_get_additional_lbfgs_options_dict("iprint", iprint),
                },
            )
            n_iter_i = _check_optimize_result(
                solver,
                opt_res,
                max_iter,
                extra_warning_msg=_LOGISTIC_SOLVER_CONVERGENCE_MSG,
            )
            w0, loss = opt_res.x, opt_res.fun
            if C_daal_multiplier == 2:
                w0 /= 2
            if w0.dtype != X.dtype and sklearn_check_version("1.9"):
                w0 = w0.astype(X.dtype)
        elif solver == "newton-cg":

            def make_ncg_funcs(f, value=False, gradient=False, hessian=False):
                daal_penaltyL2 = reg_strength / (2 * C_daal_multiplier * sw_sum)
                _obj_, X_, y_, n_samples = daal_extra_args_func(
                    classes.size,
                    w0,
                    X,
                    target,
                    0.0,
                    daal_penaltyL2,
                    fit_intercept,
                    value=value,
                    gradient=gradient,
                    hessian=hessian,
                )

                def _func_(x, *args):
                    return f(x, _obj_, *args)

                return _func_, (X_, y_, n_samples, daal_penaltyL2)

            loss_func, extra_args = make_ncg_funcs(func, value=True)
            grad_func, _ = make_ncg_funcs(grad, gradient=True)
            grad_hess_func, _ = make_ncg_funcs(hess, gradient=True)
            w0, n_iter_i = _newton_cg(
                grad_hess_func,
                loss_func,
                grad_func,
                w0,
                args=extra_args,
                maxiter=max_iter,
                tol=tol,
            )
            if C_daal_multiplier == 2:
                w0 /= 2

        else:
            raise ValueError(
                "solver must be one of {'lbfgs', 'newton-cg'}, got '%s' instead" % solver
            )

        if multi_class == "multinomial":
            if classes.size == 2:
                multi_w0 = w0[np.newaxis, :]
            else:
                multi_w0 = np.reshape(w0, (classes.size, -1))
            coefs.append(multi_w0.copy())
        else:
            coefs.append(w0.copy())

        n_iter[i] = n_iter_i

    if fit_intercept:
        for i, ci in enumerate(coefs):
            coefs[i] = np.roll(ci, -1, -1)
    else:
        for i, ci in enumerate(coefs):
            coefs[i] = np.delete(ci, 0, axis=-1)

    coefs = np.array(coefs)
    if not sklearn_check_version("1.10"):
        return coefs, np.array(Cs), n_iter
    if use_alpha:
        return coefs, np.asarray(alphas, dtype=X.dtype), None, n_iter
    return coefs, None, np.asarray(Cs, dtype=X.dtype), n_iter


def daal4py_fit(self, X, y, sample_weight=None, **params):
    which, what = logistic_module, "_logistic_regression_path"
    # Note: as of scikit-learn1.8, 'n_jobs' is deprecated for logistic regression
    # and throws a warning. Their functions still have 'n_threads' as a parameter,
    # but since 1.8, they hard-code it to 1 in the calls from logistic regression.
    # This is a workaround to avoid getting a warning. If scikit-learn removes
    # the 'n_jobs' parameter (scheduled for version 1.10), then this workaround
    # can be safely removed.
    # Note2: the function 'logistic_regression_path' takes an argument 'n_threads',
    # but does not use it. The number of threads for oneDAL is set through wrapper
    # 'control_n_jobs', which acts on the sklearnex side before calling these
    # daal4py functions for logistic regression, so setting 'n_jobs' in the estimator
    # objects at this point will have no effect on the value passed to oneDAL.
    # Note: as of 2026-05-25, the 'version' attribute in sklearn is already set
    # as '1.10.dev0', but this argument hasn't been removed.
    # TODO: remove this once scikit-learn1.8 and 1.9 are no longer supported.
    if sklearn_check_version("1.8"):
        n_jobs = self.n_jobs
        if self.n_jobs is not None:
            self.n_jobs = None
    replacer = logistic_regression_path
    try:
        setattr(which, what, replacer)
        clf = LogisticRegression_original.fit(self, X, y, sample_weight, **params)
    finally:
        setattr(which, what, lr_path_original)
        if sklearn_check_version("1.8"):
            self.n_jobs = n_jobs
    return clf


def daal4py_fit_cv(self, X, y, sample_weight=None, **params):
    which, what = logistic_module, "_logistic_regression_path"
    replacer = logistic_regression_path_cv
    try:
        setattr(which, what, replacer)
        clf = LogisticRegressionCV_original.fit(self, X, y, sample_weight, **params)
    finally:
        setattr(which, what, lr_path_original)
    return clf


def daal4py_predict(self, X, resultsToEvaluate):
    if resultsToEvaluate == "computeClassLabels":
        _function_name = "predict"
    elif resultsToEvaluate == "computeClassProbabilities":
        _function_name = "predict_proba"
    elif resultsToEvaluate == "computeClassLogProbabilities":
        _function_name = "predict_log_proba"
    else:
        raise ValueError("resultsToEvaluate must be in [computeClassLabels, \
            computeClassProbabilities, computeClassLogProbabilities]")

    _patching_status = PatchingConditionsChain(
        f"sklearn.linear_model.LogisticRegression.{_function_name}"
    )
    _dal_ready = _patching_status.and_conditions(
        [
            (
                not check_is_array_api(X),
                "Array API inputs not supported.",
            )
        ]
    )
    if not _dal_ready:
        return getattr(LogisticRegression_original, _function_name)(self, X)

    check_is_fitted(self)
    check_feature_names(self, X, reset=False)
    X = check_array(X, accept_sparse="csr", dtype=[np.float64, np.float32])
    try:
        fptype = getFPType(X)
    except ValueError:
        fptype = None

    if _function_name != "predict" and not sklearn_check_version("1.8"):
        multi_class = getattr(self, "multi_class", "auto")
        _patching_status.and_conditions(
            [
                (
                    self.classes_.size == 2
                    or _check_multi_class(
                        multi_class if multi_class != "deprecated" else "auto",
                        self.solver,
                        self.classes_.size,
                    )
                    != "ovr",
                    f"selected multiclass option is not supported for n_classes > 2.",
                ),
                (
                    not (self.classes_.size == 2 and multi_class == "multinomial"),
                    "multi_class='multinomial' not supported with binary data",
                ),
            ],
        )

    _dal_ready = _patching_status.and_conditions(
        [
            (not is_sparse(X), "X is sparse. Sparse input is not supported."),
            (
                not is_sparse(self.coef_),
                "self.coef_ is sparse. Sparse coefficients are not supported.",
            ),
            (fptype is not None, "Unable to get dtype."),
        ]
    )

    _patching_status.write_log()
    if _dal_ready:
        n_features = self.coef_.shape[1]
        if X.shape[1] != n_features:
            raise ValueError(
                f"X has {X.shape[1]} features, "
                f"but LogisticRegression is expecting {n_features} features as input"
            )
        builder = d4p.logistic_regression_model_builder(X.shape[1], len(self.classes_))
        builder.set_beta(self.coef_, self.intercept_)
        predict = d4p.logistic_regression_prediction(
            nClasses=len(self.classes_),
            fptype=fptype,
            method="defaultDense",
            resultsToEvaluate=resultsToEvaluate,
        )
        res = predict.compute(X, builder.model)
        if resultsToEvaluate == "computeClassLabels":
            res = res.prediction
            if (
                not np.array_equal(self.classes_, np.arange(0, len(self.classes_)))
                or self.classes_.dtype != X.dtype
            ):
                res = self.classes_.take(np.asarray(res, dtype=np.intp))
        elif resultsToEvaluate == "computeClassProbabilities":
            res = res.probabilities
        elif resultsToEvaluate == "computeClassLogProbabilities":
            res = res.logProbabilities
        else:
            raise ValueError("resultsToEvaluate must be in [computeClassLabels, \
                computeClassProbabilities, computeClassLogProbabilities]")
        if res.shape[1] == 1:
            res = np.ravel(res)
        return res

    if resultsToEvaluate == "computeClassLabels":
        return LogisticRegression_original.predict(self, X)
    if resultsToEvaluate == "computeClassProbabilities":
        return LogisticRegression_original.predict_proba(self, X)
    if resultsToEvaluate == "computeClassLogProbabilities":
        return LogisticRegression_original.predict_log_proba(self, X)


if sklearn_check_version("1.10"):

    def logistic_regression_path(
        X,
        y,
        *,
        classes,
        alphas=10,
        Cs=None,
        fit_intercept=True,
        max_iter=100,
        tol=1e-4,
        verbose=0,
        solver="lbfgs",
        coef=None,
        dual=False,
        intercept_scaling=1.0,
        random_state=None,
        check_input=True,
        sample_weight=None,
        l1_ratio=0.0,
        n_threads=1,
        callback_ctx=None,
        callback_params=None,
        estimator=None,
    ):
        return logistic_regression_path_dispatcher(
            "sklearn.linear_model.LogisticRegression.fit",
            X,
            y,
            classes=classes,
            pos_class=None,
            alphas=alphas,
            Cs=Cs,
            fit_intercept=fit_intercept,
            max_iter=max_iter,
            tol=tol,
            verbose=verbose,
            solver=solver,
            coef=coef,
            dual=dual,
            intercept_scaling=intercept_scaling,
            random_state=random_state,
            check_input=check_input,
            sample_weight=sample_weight,
            l1_ratio=l1_ratio,
            n_threads=n_threads,
            callback_ctx=callback_ctx,
            callback_params=callback_params,
            estimator=estimator,
        )

    def logistic_regression_path_cv(
        X,
        y,
        *,
        classes,
        alphas=10,
        Cs=None,
        fit_intercept=True,
        max_iter=100,
        tol=1e-4,
        verbose=0,
        solver="lbfgs",
        coef=None,
        dual=False,
        intercept_scaling=1.0,
        random_state=None,
        check_input=True,
        sample_weight=None,
        l1_ratio=0.0,
        n_threads=1,
        callback_ctx=None,
        callback_params=None,
        estimator=None,
    ):
        return logistic_regression_path_dispatcher(
            "sklearn.linear_model.LogisticRegressionCV.fit",
            X,
            y,
            classes=classes,
            pos_class=None,
            alphas=alphas,
            Cs=Cs,
            fit_intercept=fit_intercept,
            max_iter=max_iter,
            tol=tol,
            verbose=verbose,
            solver=solver,
            coef=coef,
            dual=dual,
            intercept_scaling=intercept_scaling,
            random_state=random_state,
            check_input=check_input,
            sample_weight=sample_weight,
            l1_ratio=l1_ratio,
            n_threads=n_threads,
            callback_ctx=callback_ctx,
            callback_params=callback_params,
            estimator=estimator,
        )

elif sklearn_check_version("1.9"):

    def logistic_regression_path(
        X,
        y,
        *,
        classes,
        Cs=10,
        fit_intercept=True,
        max_iter=100,
        tol=1e-4,
        verbose=0,
        solver="lbfgs",
        coef=None,
        class_weight=None,
        dual=False,
        penalty="l2",
        intercept_scaling=1.0,
        random_state=None,
        check_input=True,
        max_squared_sum=None,
        sample_weight=None,
        l1_ratio=None,
        n_threads=1,
        callback_ctx=None,  # Not supported
        estimator=None,  # Only used by 'callback_ctx'
    ):
        return logistic_regression_path_dispatcher(
            "sklearn.linear_model.LogisticRegression.fit",
            X,
            y,
            classes=classes,
            pos_class=None,
            Cs=Cs,
            fit_intercept=fit_intercept,
            max_iter=max_iter,
            tol=tol,
            verbose=verbose,
            solver=solver,
            coef=coef,
            class_weight=class_weight,
            dual=dual,
            penalty=penalty,
            intercept_scaling=intercept_scaling,
            random_state=random_state,
            check_input=check_input,
            max_squared_sum=max_squared_sum,
            sample_weight=sample_weight,
            l1_ratio=l1_ratio,
            n_threads=n_threads,
        )

    def logistic_regression_path_cv(
        X,
        y,
        *,
        classes,
        Cs=10,
        fit_intercept=True,
        max_iter=100,
        tol=1e-4,
        verbose=0,
        solver="lbfgs",
        coef=None,
        class_weight=None,
        dual=False,
        penalty="l2",
        intercept_scaling=1.0,
        random_state=None,
        check_input=True,
        max_squared_sum=None,
        sample_weight=None,
        l1_ratio=None,
        n_threads=1,
        callback_ctx=None,
        estimator=None,
    ):
        return logistic_regression_path_dispatcher(
            "sklearn.linear_model.LogisticRegressionCV.fit",
            X,
            y,
            classes=classes,
            pos_class=None,
            Cs=Cs,
            fit_intercept=fit_intercept,
            max_iter=max_iter,
            tol=tol,
            verbose=verbose,
            solver=solver,
            coef=coef,
            class_weight=class_weight,
            dual=dual,
            penalty=penalty,
            intercept_scaling=intercept_scaling,
            random_state=random_state,
            check_input=check_input,
            max_squared_sum=max_squared_sum,
            sample_weight=sample_weight,
            l1_ratio=l1_ratio,
            n_threads=n_threads,
        )

elif sklearn_check_version("1.8"):

    def logistic_regression_path(
        X,
        y,
        *,
        classes,
        Cs=10,
        fit_intercept=True,
        max_iter=100,
        tol=1e-4,
        verbose=0,
        solver="lbfgs",
        coef=None,
        class_weight=None,
        dual=False,
        penalty="l2",
        intercept_scaling=1.0,
        random_state=None,
        check_input=True,
        max_squared_sum=None,
        sample_weight=None,
        l1_ratio=None,
        n_threads=1,
    ):
        return logistic_regression_path_dispatcher(
            "sklearn.linear_model.LogisticRegression.fit",
            X,
            y,
            classes=classes,
            pos_class=None,
            Cs=Cs,
            fit_intercept=fit_intercept,
            max_iter=max_iter,
            tol=tol,
            verbose=verbose,
            solver=solver,
            coef=coef,
            class_weight=class_weight,
            dual=dual,
            penalty=penalty,
            intercept_scaling=intercept_scaling,
            random_state=random_state,
            check_input=check_input,
            max_squared_sum=max_squared_sum,
            sample_weight=sample_weight,
            l1_ratio=l1_ratio,
            n_threads=n_threads,
        )

    def logistic_regression_path_cv(
        X,
        y,
        *,
        classes,
        Cs=10,
        fit_intercept=True,
        max_iter=100,
        tol=1e-4,
        verbose=0,
        solver="lbfgs",
        coef=None,
        class_weight=None,
        dual=False,
        penalty="l2",
        intercept_scaling=1.0,
        random_state=None,
        check_input=True,
        max_squared_sum=None,
        sample_weight=None,
        l1_ratio=None,
        n_threads=1,
    ):
        return logistic_regression_path_dispatcher(
            "sklearn.linear_model.LogisticRegressionCV.fit",
            X,
            y,
            classes=classes,
            pos_class=None,
            Cs=Cs,
            fit_intercept=fit_intercept,
            max_iter=max_iter,
            tol=tol,
            verbose=verbose,
            solver=solver,
            coef=coef,
            class_weight=class_weight,
            dual=dual,
            penalty=penalty,
            intercept_scaling=intercept_scaling,
            random_state=random_state,
            check_input=check_input,
            max_squared_sum=max_squared_sum,
            sample_weight=sample_weight,
            l1_ratio=l1_ratio,
            n_threads=n_threads,
        )

else:

    def logistic_regression_path(
        X,
        y,
        pos_class=None,
        Cs=10,
        fit_intercept=True,
        max_iter=100,
        tol=1e-4,
        verbose=0,
        solver="lbfgs",
        coef=None,
        class_weight=None,
        dual=False,
        penalty="l2",
        intercept_scaling=1.0,
        multi_class="auto",
        random_state=None,
        check_input=True,
        max_squared_sum=None,
        sample_weight=None,
        l1_ratio=None,
        n_threads=1,
    ):
        return logistic_regression_path_dispatcher(
            "sklearn.linear_model.LogisticRegression.fit",
            X,
            y,
            classes=None,
            pos_class=pos_class,
            Cs=Cs,
            fit_intercept=fit_intercept,
            max_iter=max_iter,
            tol=tol,
            verbose=verbose,
            solver=solver,
            coef=coef,
            class_weight=class_weight,
            dual=dual,
            penalty=penalty,
            intercept_scaling=intercept_scaling,
            multi_class=multi_class,
            random_state=random_state,
            check_input=check_input,
            max_squared_sum=max_squared_sum,
            sample_weight=sample_weight,
            l1_ratio=l1_ratio,
            n_threads=n_threads,
        )

    def logistic_regression_path_cv(
        X,
        y,
        pos_class=None,
        Cs=10,
        fit_intercept=True,
        max_iter=100,
        tol=1e-4,
        verbose=0,
        solver="lbfgs",
        coef=None,
        class_weight=None,
        dual=False,
        penalty="l2",
        intercept_scaling=1.0,
        multi_class="auto",
        random_state=None,
        check_input=True,
        max_squared_sum=None,
        sample_weight=None,
        l1_ratio=None,
        n_threads=1,
    ):
        return logistic_regression_path_dispatcher(
            "sklearn.linear_model.LogisticRegressionCV.fit",
            X,
            y,
            classes=None,
            pos_class=pos_class,
            Cs=Cs,
            fit_intercept=fit_intercept,
            max_iter=max_iter,
            tol=tol,
            verbose=verbose,
            solver=solver,
            coef=coef,
            class_weight=class_weight,
            dual=dual,
            penalty=penalty,
            intercept_scaling=intercept_scaling,
            multi_class=multi_class,
            random_state=random_state,
            check_input=check_input,
            max_squared_sum=max_squared_sum,
            sample_weight=sample_weight,
            l1_ratio=l1_ratio,
            n_threads=n_threads,
        )


def logistic_regression_path_dispatcher(
    patching_log_class_name,
    X,
    y,
    classes=None,
    pos_class=None,
    alphas=None,
    Cs=10,
    fit_intercept=True,
    max_iter=100,
    tol=1e-4,
    verbose=0,
    solver="lbfgs",
    coef=None,
    class_weight=None,
    dual=False,
    penalty="l2",
    intercept_scaling=1.0,
    multi_class="auto",
    random_state=None,
    check_input=True,
    max_squared_sum=None,
    sample_weight=None,
    l1_ratio=None,
    n_threads=1,
    callback_ctx=None,
    callback_params=None,
    estimator=None,
):

    _patching_status = PatchingConditionsChain(patching_log_class_name)
    _dal_ready = _patching_status.and_conditions(
        [
            (
                solver
                in ["lbfgs"]
                + (["newton-cg"] if "SKLEARNEX_PREVIEW" in os.environ else []),
                f"'{solver}' solver is not supported. "
                "Only 'lbfgs' and 'newton-cg' solvers are supported. 'newton-cg' is only supported in preview mode.",
            ),
            (not is_sparse(X), "X is sparse. Sparse input is not supported."),
            (
                not check_is_array_api(X),
                "Array API inputs not supported.",
            ),
            (sample_weight is None, "Sample weights are not supported."),
            (class_weight is None, "Class weights are not supported."),
            (
                sklearn_check_version("1.10")
                or penalty
                in (["l2", "deprecated"] if sklearn_check_version("1.8") else ["l2"]),
                "Penalties other than l2 are not supported.",
            ),
            (not l1_ratio, "L1 regularization is not supported."),
            (
                not (solver == "newton-cg" and not fit_intercept),
                "'newton-cg' solver without intercept is not supported.",
            ),
            (not dual, "Dual problem formulation is not supported."),
            (max_squared_sum is None, "'max_squared_sum' is not supported."),
            (
                callback_ctx is None or not hasattr(estimator, "_skl_callbacks"),
                "Callbacks are not supported.",
            ),
        ]
    )
    if not _dal_ready:
        _patching_status.write_log()
        if sklearn_check_version("1.10"):
            # 'class_weight' is folded into 'sample_weight' by the caller.
            return lr_path_original(
                X,
                y,
                classes=classes,
                alphas=alphas,
                Cs=Cs,
                fit_intercept=fit_intercept,
                max_iter=max_iter,
                tol=tol,
                verbose=verbose,
                solver=solver,
                coef=coef,
                dual=dual,
                intercept_scaling=intercept_scaling,
                random_state=random_state,
                check_input=check_input,
                sample_weight=sample_weight,
                l1_ratio=l1_ratio,
                n_threads=n_threads,
                callback_ctx=callback_ctx,
                callback_params=callback_params,
                estimator=estimator,
            )
        elif sklearn_check_version("1.8"):
            return lr_path_original(
                X,
                y,
                classes=classes,
                Cs=Cs,
                fit_intercept=fit_intercept,
                max_iter=max_iter,
                tol=tol,
                verbose=verbose,
                solver=solver,
                coef=coef,
                class_weight=class_weight,
                dual=dual,
                penalty=penalty,
                intercept_scaling=intercept_scaling,
                random_state=random_state,
                check_input=check_input,
                max_squared_sum=max_squared_sum,
                sample_weight=sample_weight,
                l1_ratio=l1_ratio,
                n_threads=n_threads,
            )
        else:
            return lr_path_original(
                X,
                y,
                pos_class=pos_class,
                Cs=Cs,
                fit_intercept=fit_intercept,
                max_iter=max_iter,
                tol=tol,
                verbose=verbose,
                solver=solver,
                coef=coef,
                class_weight=class_weight,
                dual=dual,
                penalty=penalty,
                intercept_scaling=intercept_scaling,
                multi_class=multi_class,
                random_state=random_state,
                check_input=check_input,
                max_squared_sum=max_squared_sum,
                sample_weight=sample_weight,
                l1_ratio=l1_ratio,
                n_threads=n_threads,
            )

    res = logistic_regression_path_d4p(
        X,
        y,
        classes=classes,
        pos_class=pos_class,
        alphas=alphas,
        Cs=Cs,
        fit_intercept=fit_intercept,
        max_iter=max_iter,
        tol=tol,
        verbose=verbose,
        solver=solver,
        coef=coef,
        class_weight=class_weight,
        dual=dual,
        penalty=penalty,
        intercept_scaling=intercept_scaling,
        multi_class=multi_class,
        random_state=random_state,
        check_input=check_input,
        max_squared_sum=max_squared_sum,
        sample_weight=sample_weight,
        l1_ratio=l1_ratio,
        n_threads=n_threads,
    )

    _patching_status.write_log()
    return res


@control_n_jobs(
    decorated_methods=["fit", "predict", "predict_proba", "predict_log_proba"]
)
class LogisticRegression(LogisticRegression_original):
    __doc__ = LogisticRegression_original.__doc__

    _parameter_constraints: dict = {**LogisticRegression_original._parameter_constraints}

    def __init__(
        self,
        penalty="l2",
        dual=False,
        tol=1e-4,
        C=1.0,
        fit_intercept=True,
        intercept_scaling=1,
        class_weight=None,
        random_state=None,
        solver="lbfgs",
        max_iter=100,
        multi_class="auto",
        verbose=0,
        warm_start=False,
        n_jobs=None,
        l1_ratio=None,
    ):
        self.penalty = penalty
        self.dual = dual
        self.tol = tol
        self.C = C
        self.fit_intercept = fit_intercept
        self.intercept_scaling = intercept_scaling
        self.class_weight = class_weight
        self.random_state = random_state
        self.solver = solver
        self.max_iter = max_iter
        self.multi_class = multi_class
        self.verbose = verbose
        self.warm_start = warm_start
        self.n_jobs = n_jobs
        self.l1_ratio = l1_ratio

    def fit(self, X, y, sample_weight=None):
        check_feature_names(self, X, reset=True)
        self._validate_params()
        return daal4py_fit(self, X, y, sample_weight)

    def predict(self, X):
        return daal4py_predict(self, X, "computeClassLabels")

    def predict_log_proba(self, X):
        return daal4py_predict(self, X, "computeClassLogProbabilities")

    def predict_proba(self, X):
        return daal4py_predict(self, X, "computeClassProbabilities")

    fit.__doc__ = LogisticRegression_original.fit.__doc__
    predict.__doc__ = LogisticRegression_original.predict.__doc__
    predict_log_proba.__doc__ = LogisticRegression_original.predict_log_proba.__doc__
    predict_proba.__doc__ = LogisticRegression_original.predict_proba.__doc__


@control_n_jobs(
    decorated_methods=["fit", "predict", "predict_proba", "predict_log_proba"]
)
class LogisticRegressionCV(LogisticRegressionCV_original):

    def fit(self, X, y, sample_weight=None, **params):
        return daal4py_fit_cv(self, X, y, sample_weight, **params)

    def predict(self, X):
        return daal4py_predict(self, X, "computeClassLabels")

    def predict_log_proba(self, X):
        return daal4py_predict(self, X, "computeClassLogProbabilities")

    def predict_proba(self, X):
        return daal4py_predict(self, X, "computeClassProbabilities")

    __doc__ = LogisticRegressionCV_original.__doc__
    fit.__doc__ = LogisticRegressionCV_original.fit.__doc__
    predict.__doc__ = LogisticRegressionCV_original.predict.__doc__
    predict_log_proba.__doc__ = LogisticRegressionCV_original.predict_log_proba.__doc__
    predict_proba.__doc__ = LogisticRegressionCV_original.predict_proba.__doc__
