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
from array_api_compat import is_array_api_obj
from numpy.testing import assert_array_equal

from daal4py.sklearn._utils import sklearn_check_version
from onedal.tests.utils._dataframes_support import _as_numpy

if sklearn_check_version("1.9"):
    import warnings

    from sklearn.utils._array_api import get_namespace_and_device

    __all__ = [
        "assert_same_namespace",
        "assert_public_attributes_are_in_namespace",
        "assert_same_attributes",
    ]

    def assert_same_namespace(a, b):
        xp_a, _, device_a = get_namespace_and_device(a)
        xp_b, _, device_b = get_namespace_and_device(b)
        assert xp_a == xp_b
        assert device_a == device_b

    # TODO: revisit these attributes once scikit-learn 1.10 decides
    # on the logic for their type and what happens after moving estimators.
    UNMOVABLE_ATTRIBUTES = [
        "classes_",
        "feature_names_in_",
    ]

    def assert_public_attributes_are_in_namespace(estimator, xp, device, attrs_skip=None):
        if attrs_skip is None:
            attrs_skip = list()
        for attr in dir(estimator):
            if (
                attr not in UNMOVABLE_ATTRIBUTES
                and not attr.startswith("_")
                and attr.endswith("_")
                and is_array_api_obj(getattr(estimator, attr))
                and attr not in attrs_skip
            ):
                xp_obj, _, device_obj = get_namespace_and_device(getattr(estimator, attr))
                assert (
                    xp_obj == xp
                ), f"Failed namespace check for '{attr}' (got: {xp_obj}, expected: {xp})"
                assert (
                    device_obj == device
                ), f"Failed device check for '{attr}' (got: {device_obj}, expected: {device})"

    def assert_same_attributes(obj_check, obj_reference, attrs_skip=None):
        # Warning is thrown whenever oneDAL hyperparameters (like block sizes)
        # are accessed through Python
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            attrs_check = dir(obj_check)
            attrs_reference = dir(obj_reference)
        if attrs_skip is None:
            attrs_skip = list()
        for attr in attrs_reference:
            if attr not in attrs_skip:
                assert (
                    attr in attrs_check
                ), f"Attribute '{attr}' from reference missing in object to check"

else:
    __all__ = []


def assert_same_partition(expected, result, special_labels=(-1,)):
    """Check two clusterings for the same partition, up to a renaming of clusters.

    Parameters
    ----------
    expected : array-like of shape (n_samples,)
        Reference cluster labels.
    result : array-like of shape (n_samples,)
        Cluster labels to check.
    special_labels : tuple of int, default=(-1,)
        Labels that mark samples outside every cluster, such as noise; they
        must match exactly instead of up to renaming.
    """
    expected, result = _as_numpy(expected), _as_numpy(result)
    assert expected.shape == result.shape
    for special in special_labels:
        assert_array_equal(expected == special, result == special)
    pairs = set(zip(expected.tolist(), result.tolist()))
    assert len(pairs) == len(set(expected.tolist())) == len(set(result.tolist()))


__all__ += ["assert_same_partition"]
