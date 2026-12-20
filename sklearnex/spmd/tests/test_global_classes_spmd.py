# ==============================================================================
# Copyright contributors to the oneDAL project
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

from functools import reduce
from typing import Any

import numpy as np
import pytest
from numpy.testing import assert_array_equal
from sklearn.utils._array_api import get_namespace

from onedal.tests.utils._dataframes_support import (
    _as_numpy,
    _assert_in_namespace,
    _convert_to_dataframe,
    get_dataframes_and_queues,
)
from sklearnex import config_context
from sklearnex.base import oneDALEstimator
from sklearnex.ensemble import RandomForestClassifier
from sklearnex.linear_model import LogisticRegression
from sklearnex.neighbors import KNeighborsClassifier
from sklearnex.spmd import _global_classes
from sklearnex.spmd._global_classes import GlobalClassesMixin


def _fake_union(
    monkeypatch: pytest.MonkeyPatch, other_ranks_classes: list[list[Any]]
) -> None:
    """Make the union over ranks include the given classes of other ranks."""
    others = [np.asarray(c) for c in other_ranks_classes]
    monkeypatch.setattr(
        _global_classes,
        "_union_over_ranks",
        lambda classes: reduce(np.union1d, others, classes),
    )


def test_default_sync_classes_is_identity():
    classes, y_encoded = np.array([1, 2]), np.array([0, 1, 1])
    synced_classes, synced_y = oneDALEstimator()._sync_classes(classes, y_encoded)
    assert synced_classes is classes
    assert synced_y is y_encoded


@pytest.mark.parametrize(
    "y,other_ranks_classes,expected",
    [
        # string labels, partially overlapping
        (np.array(["b", "a", "b"]), [["b", "c"]], ["a", "b", "c"]),
        # integer labels with gaps, disjoint between ranks
        (np.array([30, 10, 30]), [[20], [50]], [10, 20, 30, 50]),
        # local y lacks most classes
        (np.array([7, 7]), [[3, 11], [3]], [3, 7, 11]),
        # single rank matches the batch result
        (np.array([2, 0, 2, 1]), [], [0, 1, 2]),
    ],
)
def test_sync_classes(monkeypatch, y, other_ranks_classes, expected):
    _fake_union(monkeypatch, other_ranks_classes)
    classes, y_encoded = np.unique(y, return_inverse=True)

    classes, y_encoded = GlobalClassesMixin()._sync_classes(classes, y_encoded)

    assert_array_equal(classes, expected)
    assert_array_equal(classes[y_encoded], y)


def test_sync_classes_without_encoding(monkeypatch):
    _fake_union(monkeypatch, [[0, 4]])
    classes, y_encoded = GlobalClassesMixin()._sync_classes(np.array([1, 4]))
    assert_array_equal(classes, [0, 1, 4])
    assert y_encoded is None


@pytest.mark.parametrize(
    "dataframe,queue",
    get_dataframes_and_queues(dataframe_filter_="numpy,dpnp,torch,array_api"),
)
def test_sync_classes_keeps_namespace(monkeypatch, dataframe, queue):
    _fake_union(monkeypatch, [[1.0, 5.0]])
    y = _convert_to_dataframe(
        np.array([4.0, 1.0, 4.0]), sycl_queue=queue, target_df=dataframe
    )

    with config_context(array_api_dispatch=True):
        xp, _ = get_namespace(y)
        if hasattr(xp, "unique_inverse"):
            classes, y_encoded = xp.unique_inverse(y)
        else:
            classes, y_encoded = xp.unique(y, return_inverse=True)
        classes, y_encoded = GlobalClassesMixin()._sync_classes(classes, y_encoded)

    _assert_in_namespace(classes, dataframe, device=queue)
    _assert_in_namespace(y_encoded, dataframe, device=queue)
    assert_array_equal(_as_numpy(classes), [1.0, 4.0, 5.0])
    assert_array_equal(_as_numpy(y_encoded), [1, 0, 1])


@pytest.mark.parametrize("estimator", [RandomForestClassifier, KNeighborsClassifier])
@pytest.mark.parametrize(
    "dataframe,queue", get_dataframes_and_queues(dataframe_filter_="numpy,array_api")
)
def test_batch_classifiers_use_global_classes(monkeypatch, estimator, dataframe, queue):
    # Another rank holds class 11, which is absent from the local labels
    _fake_union(monkeypatch, [[11]])
    est = type(estimator.__name__, (GlobalClassesMixin, estimator), {})()
    y = np.repeat([3, 7], 10)
    X = np.arange(40, dtype=np.float64).reshape(-1, 2)
    X_df = _convert_to_dataframe(X, sycl_queue=queue, target_df=dataframe)
    y_df = _convert_to_dataframe(y, sycl_queue=queue, target_df=dataframe)

    with config_context(array_api_dispatch=dataframe != "numpy"):
        est.fit(X_df, y_df)
        result = est.predict(X_df)
        proba = est.predict_proba(X_df)

    assert_array_equal(_as_numpy(est.classes_), [3, 7, 11])
    assert_array_equal(_as_numpy(result), y)
    assert proba.shape == (20, 3)


def test_logistic_regression_support_check_uses_global_classes(monkeypatch):
    X = np.arange(10, dtype=np.float64).reshape(-1, 2)
    y = np.zeros(5, dtype=np.int64)
    kwargs = {"solver": "newton-cg"}

    # One local class is not binary classification without the other ranks
    est = LogisticRegression(**kwargs)
    assert not est._onedal_gpu_fit_supported("fit", X, y, None).get_status()

    # The other rank holds the second class
    _fake_union(monkeypatch, [[1]])
    est = type("LogisticRegression", (GlobalClassesMixin, LogisticRegression), {})(
        **kwargs
    )
    assert est._onedal_gpu_fit_supported("fit", X, y, None).get_status()


@pytest.mark.mpi
def test_sync_classes_mpi():
    MPI = pytest.importorskip("mpi4py.MPI")
    comm = MPI.COMM_WORLD
    # Each rank holds one shared and one rank-specific string label
    y = np.array(["shared", f"rank{comm.Get_rank()}"], dtype=object)
    classes, y_encoded = np.unique(y, return_inverse=True)

    classes, y_encoded = GlobalClassesMixin()._sync_classes(classes, y_encoded)

    expected = np.unique(["shared"] + [f"rank{r}" for r in range(comm.Get_size())])
    assert_array_equal(classes, expected)
    assert_array_equal(classes[y_encoded], y)
