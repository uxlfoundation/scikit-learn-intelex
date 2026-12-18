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

import os
import platform
import subprocess
from functools import partial
from inspect import Parameter, getattr_static, isclass, signature

import numpy as np
import pandas as pd
import polars as pl
from numpy.testing import assert_allclose
from scipy import sparse as sp
from sklearn import clone
from sklearn.base import (
    BaseEstimator,
    ClassifierMixin,
    ClusterMixin,
    OutlierMixin,
    RegressorMixin,
    TransformerMixin,
)
from sklearn.datasets import load_diabetes, load_iris
from sklearn.neighbors._base import KNeighborsMixin
from sklearn.utils.validation import check_is_fitted

from daal4py.sklearn._utils import daal_check_version
from onedal.datatypes import from_table, to_table
from onedal.tests.utils._dataframes_support import _as_numpy, _convert_to_dataframe
from sklearnex import (
    config_context,
    get_patch_map,
    patch_sklearn,
    sklearn_is_patched,
    unpatch_sklearn,
)
from sklearnex.basic_statistics import BasicStatistics, IncrementalBasicStatistics
from sklearnex.dispatcher import _is_preview_enabled
from sklearnex.dummy import DummyRegressor
from sklearnex.linear_model import LogisticRegression
from sklearnex.neighbors import (
    KNeighborsClassifier,
    KNeighborsRegressor,
    LocalOutlierFactor,
    NearestNeighbors,
)
from sklearnex.svm import SVC, NuSVC

# Single source of truth for whether the centralized tests are running with preview
# estimators in scope. It is read once at import so that the estimator dictionaries
# below and the design rule checks cannot disagree about it mid-session.
PREVIEW_ENABLED: bool = _is_preview_enabled()

# This is meant to be enabled whenever centralized tests are run.
# They all import from this file so this ensures it gets enabled
# before patching happens when running tests by name.
os.environ["SKLEARNEX_ENABLE_DUMMY"] = "1"


def is_preview_exempt(obj) -> bool:
    """Whether a preview estimator is excused from the repository-wide design rules.

    Parameters
    ----------
    obj : class or instance
        sklearn or sklearnex estimator

    Returns
    -------
    bool
        True when ``obj`` is defined in ``sklearnex.preview`` and preview mode is
        not enabled. Enabling preview mode holds preview estimators to the same
        design rules as the rest of sklearnex.
    """
    return "preview" in obj.__module__ and not PREVIEW_ENABLED


def _load_all_models(with_sklearnex=True, estimator=True):
    """Convert sklearnex patch_map into a dictionary of estimators or functions

    Parameters
    ----------
    with_sklearnex: bool (default=True)
        Discover estimators and methods with sklearnex patching enabled (True)
        or disabled (False) from the sklearnex patch_map

    estimator: bool (default=True)
        yield estimators (True) or functions (False)

    Returns
    -------
    dict: {name:estimator}
        estimator is a class or function from sklearn or sklearnex
    """
    # insure that patch state is correct as dictated by patch_sklearn boolean
    # and return it to the previous state no matter what occurs.
    already_patched_map = sklearn_is_patched(return_map=True)
    already_patched = any(already_patched_map.values())
    try:
        if with_sklearnex:
            patch_sklearn(preview=True)
        elif already_patched:
            unpatch_sklearn()

        models = {}
        for patch_infos in get_patch_map().values():
            candidate = getattr(patch_infos[0], patch_infos[1], None)
            if candidate is not None and isclass(candidate) == estimator:
                if not estimator or issubclass(candidate, BaseEstimator):
                    models[patch_infos[1]] = candidate
    finally:
        if with_sklearnex:
            unpatch_sklearn()
        # both branches are now in an unpatched state, repatch as necessary
        if already_patched:
            patch_sklearn(name=[i for i in already_patched_map if already_patched_map[i]])

    return models


PATCHED_MODELS = _load_all_models(with_sklearnex=True)
UNPATCHED_MODELS = _load_all_models(with_sklearnex=False)

PATCHED_FUNCTIONS = _load_all_models(with_sklearnex=True, estimator=False)
UNPATCHED_FUNCTIONS = _load_all_models(with_sklearnex=False, estimator=False)

mixin_map = [
    [
        ClassifierMixin,
        ["decision_function", "predict", "predict_proba", "predict_log_proba", "score"],
        "classification",
    ],
    [RegressorMixin, ["predict", "score"], "regression"],
    [ClusterMixin, ["fit_predict"], "classification"],
    [TransformerMixin, ["fit_transform", "transform", "score"], "classification"],
    [OutlierMixin, ["fit_predict", "predict"], "classification"],
    [KNeighborsMixin, ["kneighbors"], None],
]


class sklearn_clone_dict(dict):
    """Special dict type for returning state-free sklearn/sklearnex estimators
    with the same parameters"""

    def __getitem__(self, key):
        return clone(super().__getitem__(key))


# Special dictionary of sklearnex estimators which must be specifically tested, this
# could be because of supported non-default parameters, blocked support via sklearn's
# 'available_if' decorator, or not being a native sklearn estimator (i.e. those not in
# the default PATCHED_MODELS dictionary)
SPECIAL_INSTANCES = sklearn_clone_dict(
    {
        str(i): i
        for i in [
            LocalOutlierFactor(novelty=True),
            SVC(probability=True),
            NuSVC(probability=True),
            KNeighborsClassifier(algorithm="brute"),
            KNeighborsRegressor(algorithm="brute"),
            NearestNeighbors(algorithm="brute"),
            LogisticRegression(solver="newton-cg"),
            BasicStatistics(),
            IncrementalBasicStatistics(),
            DummyRegressor(strategy="constant", constant=1.0),  # val set to 1 arbitrarily
        ]
    }
)

# brute force is a separate oneDAL method, and centers are extra oneDAL results
if PREVIEW_ENABLED and daal_check_version((2026, "P", 300)):
    from sklearnex.preview.cluster import HDBSCAN

    for _instance in (HDBSCAN(algorithm="brute"), HDBSCAN(store_centers="both")):
        SPECIAL_INSTANCES[str(_instance)] = _instance


# Some estimators have methods that are dynamically defined through '@available_if'
# after the object has been fitted. The tests check for their existence by calling
# 'hasattr' before fitting, which might miss them, hence the need for this function
def check_is_dynamic_method(estimator: object, method: str) -> bool:
    if isinstance(estimator, type):
        estimator = estimator()
    if hasattr(estimator, method):
        return False
    try:
        attr = getattr_static(estimator, method)
        return hasattr(attr, "fn")
    except AttributeError:
        return False


def gen_models_info(algorithms, required_inputs=["X", "y"], fit=False, daal4py=True):
    """Generate estimator-attribute pairs for pytest test collection.

    Parameters
    ----------
    algorithms : iterable (list, tuple, 1D array-like object)
        Iterable of valid sklearnex estimators or keys from PATCHED_MODELS

    required_inputs : list, tuple of strings or None
        list of required args/kwargs for callable attribute (only non-private,
        non-BaseEstimator attributes).  Only one must be present, None
        signifies taking all non-private attributes, callable or not.

    fit: bool (default False)
        Include "fit" method as an estimator-attribute pair

    daal4py: bool (default True)
        Include daal4py estimators in estimator-attribute list

    Returns
    -------
    list of 2-element tuples: (estimator, string)
        Returns a list of valid methods or attributes without "fit"
    """
    output = []
    for estimator in algorithms:

        if estimator in PATCHED_MODELS:
            est = PATCHED_MODELS[estimator]
        elif estimator in SPECIAL_INSTANCES:
            est = SPECIAL_INSTANCES[estimator].__class__
        elif isinstance(algorithms[estimator], BaseEstimator):
            est = algorithms[estimator].__class__
        else:
            raise KeyError(f"Unrecognized sklearnex estimator: {estimator}")

        if not daal4py and est.__module__.startswith("daal4py"):
            continue

        # remove BaseEstimator methods (get_params, set_params)
        candidates = set(dir(est)) - set(dir(BaseEstimator))
        # remove private methods
        candidates = set([attr for attr in candidates if not attr.startswith("_")])
        # required to enable other methods
        if not fit:
            candidates = candidates - {"fit"}

        # allow only callable methods with any of the required inputs
        if required_inputs:
            methods = []
            for attr in candidates:
                attribute = getattr_static(est, attr)
                if not callable(attribute) and hasattr(attribute, "fn"):
                    attribute = attribute.fn
                if callable(attribute):
                    params = signature(attribute).parameters
                    if any([inp in params for inp in required_inputs]):
                        methods += [attr]
        else:
            methods = candidates

        # Filter out dynamic methods gated by @available_if that are not
        # available with the estimator's current parameters (e.g.,
        # SVC.predict_proba when probability=False, LOF.predict when
        # novelty=False). These are deterministic at instantiation.
        if methods:
            if estimator in SPECIAL_INSTANCES:
                instance = SPECIAL_INSTANCES[estimator]
            else:
                instance = est()
            methods = [
                m
                for m in methods
                if hasattr(instance, m) or not check_is_dynamic_method(instance, m)
            ]

        output += (
            [(estimator, method) for method in methods]
            if methods
            else [(estimator, None)]
        )

    # In the case that no methods are available, set method to None.
    # This will allow estimators without mixins to still test the fit
    # method in various tests.
    return output


def call_method(estimator, method, X, y, **kwargs):
    """Generalized interface to call most sklearn estimator methods

    Parameters
    ----------
    estimator : sklearn or sklearnex estimator instance

    method: string
        Valid callable method to estimator

    X: array-like
        data

    y: array-like (for 'score', 'partial-fit', and 'path')
        X-dependent data

    **kwargs: keyword dict
        keyword arguments to estimator.method

    Returns
    -------
    return value from estimator.method
    """
    # useful for repository wide testing

    func = getattr(estimator, method)
    argdict = signature(func).parameters
    argnum = len(
        [
            i
            for i in argdict
            if (argdict[i].default == Parameter.empty or i in ["X", "y"]) and i != "self"
        ]
    )

    if method == "inverse_transform" and hasattr(estimator, "n_components_"):
        # PCA's inverse_transform takes (n_samples, n_components)
        data = (
            (X[:, : estimator.n_components_],)
            if X.shape[1] != estimator.n_components_
            else (X,)
        )
    else:
        data = (X, y)[:argnum]

    return func(*data, **kwargs)


def _gen_dataset_type(est):
    # est should be an estimator or estimator class
    # dataset initialized to classification, but will be swapped
    # for other types as necessary. Private method.
    dataset = "classification"
    estimator = est.__class__ if isinstance(est, BaseEstimator) else est

    for mixin, _, data in mixin_map:
        if issubclass(estimator, mixin) and data is not None:
            dataset = data
    return dataset


_dataset_dict = {
    "classification": [partial(load_iris, return_X_y=True)],
    "regression": [partial(load_diabetes, return_X_y=True)],
}


def gen_dataset(
    est,
    datasets=_dataset_dict,
    sparse=False,
    queue=None,
    target_df=None,
    dtype=None,
):
    """Generate dataset for pytest testing.

    Parameters
    ----------
    est : sklearn or sklearnex estimator class
        Must inherit an sklearn Mixin or sklearn's BaseEstimator

    dataset: dataset dict
        Dictionary with keys "classification" and/or "regression"
        Value must be a list of object which yield X, y array
        objects when called, ideally using a lambda or
        functools.partial.

    sparse: bool (default False)
        Convert X data to a scipy.sparse csr_matrix format.

    queue: SYCL queue or None
        Queue necessary for device offloading following the
        SYCL 2020 standard, usually generated by dpctl.

    target_df: string or None
        dataframe type for returned dataset, as dictated by
        onedal's _convert_to_dataframe.

    dtype: numpy dtype or None
       target datatype for returned datasets (see DTYPES).

    Returns
    -------
    list of 2-element list X,y: (array-like, array-like)
        list of datasets for analysis
    """
    dataset_type = _gen_dataset_type(est)
    output = []
    # load data
    flag = dtype is None

    for func in datasets[dataset_type]:
        X, y = func()
        if flag:
            dtype = X.dtype if hasattr(X, "dtype") else np.float64

        if sparse:
            X = sp.csr_matrix(X)
        else:
            X = _convert_to_dataframe(
                X, sycl_queue=queue, target_df=target_df, dtype=dtype
            )
            y = _convert_to_dataframe(
                y, sycl_queue=queue, target_df=target_df, dtype=dtype
            )
        output += [[X, y]]
    return output


def gen_sparse_dataset(row_count, column_count, **kwargs):
    """Generate sparse dataset for pytest testing.

    Parameters
    ----------
    row_count : number of rows in dataset

    column_count: number of columns in dataset

    kwargs: keyword arguments for scipy.sparse.random_array or scipy.sparse.random

    Returns
    -------
    scipy.sparse random matrix or array depending on scipy version
    """
    if hasattr(sp, "random_array"):
        return sp.random_array((row_count, column_count), **kwargs)
    else:
        return sp.random(row_count, column_count, **kwargs)


DTYPES = [
    np.int8,
    np.int16,
    np.int32,
    np.int64,
    np.float16,
    np.float32,
    np.float64,
    np.uint8,
    np.uint16,
    np.uint32,
    np.uint64,
]


def _get_processor_info():
    proc = ""
    if platform.system() == "Linux":
        proc = (
            subprocess.check_output(["/usr/bin/cat", "/proc/cpuinfo"])
            .strip()
            .decode("utf-8")
        )
    elif platform.system() == "Windows":
        proc = platform.processor()
    elif platform.system() == "Darwin":
        proc = (
            subprocess.check_output(["/usr/bin/sysctl", "-n", "machdep.cpu.brand_string"])
            .strip()
            .decode("utf-8")
        )

    return proc


class DummyEstimator(BaseEstimator):

    def fit(self, X, y=None):
        X_table = to_table(X)
        y_table = to_table(y)
        # The presence of the fitted attributes (ending with a trailing
        # underscore) is required for the correct check. The cleanup of
        # the memory will occur at the estimator instance deletion.
        self.x_attr_ = from_table(X_table, like=X)
        self.y_attr_ = from_table(y_table, like=X if y is None else y)

        return self

    def predict(self, X):
        # Checks if the estimator is fitted by verifying the presence of
        # fitted attributes (ending with a trailing underscore).
        check_is_fitted(self)
        X_table = to_table(X)
        returned_X = from_table(X_table, like=X)

        return returned_X


def assert_transform_output_matches_default(estimator, X, transform_output, method):
    """The polars/pandas transform_output wrapping must preserve the values of the
    default (un-wrapped) output, independent of input type/device. Both ways of
    requesting it -- the ``transform_output`` config and ``set_output`` on the
    estimator -- are checked."""
    default = _as_numpy(getattr(estimator, method)(X))
    expected_type = pl.DataFrame if transform_output == "polars" else pd.DataFrame

    # 1) global config_context(transform_output=...)
    with config_context(transform_output=transform_output):
        out = getattr(estimator, method)(X)
    assert isinstance(out, expected_type)
    assert_allclose(out.to_numpy(), default, rtol=1e-5, atol=1e-5)

    # 2) per-estimator set_output(transform=...). Restore the original config
    # afterwards -- set_output("default") would *pin* it and override (1) on a
    # later call with the same estimator.
    original_config = getattr(estimator, "_sklearn_output_config", {}).copy()
    estimator.set_output(transform=transform_output)
    try:
        out = getattr(estimator, method)(X)
        assert isinstance(out, expected_type)
        assert_allclose(out.to_numpy(), default, rtol=1e-5, atol=1e-5)
    finally:
        estimator._sklearn_output_config = original_config
