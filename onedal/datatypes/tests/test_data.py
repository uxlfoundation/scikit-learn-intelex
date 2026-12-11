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

import gc

import array_api_strict
import numpy as np
import pytest
import scipy.sparse as sp
from numpy.testing import assert_allclose, assert_array_equal

from daal4py.sklearn._utils import _package_check_version
from onedal import _default_backend, _dpc_backend
from onedal._device_offload import supports_queue
from onedal.datatypes import from_table, return_type_constructor, to_table
from onedal.tests.utils._dataframes_support import (
    torch_available,
)
from onedal.utils._third_party import dpctl_available

backend = _dpc_backend or _default_backend

if dpctl_available:
    from onedal.datatypes.tests.common import (
        _assert_sua_iface_fields,
        _assert_tensor_attr,
    )

from daal4py.sklearn._utils import get_dtype
from onedal.basic_statistics import BasicStatistics
from onedal.cluster.dbscan import DBSCAN
from onedal.primitives import linear_kernel
from onedal.tests.utils._dataframes_support import (
    _as_numpy,
    _convert_to_dataframe,
    array_api_modules,
    get_dataframes_and_queues,
)
from onedal.tests.utils._device_selection import get_queues

if torch_available:
    import torch

data_shapes = [
    pytest.param((1000, 100), id="(1000, 100)"),  # 2-D array
    pytest.param((2000, 50), id="(2000, 50)"),  # 2-D array
    pytest.param((50, 1), id="(50, 1)"),  # 2-D array
    pytest.param((1, 50), id="(1, 50)"),  # 2-D array
    pytest.param((50,), id="(50,)"),  # 1-D array
]

unsupported_data_shapes = [
    pytest.param((2, 3, 4), id="(2, 3, 4)"),
    pytest.param((2, 3, 4, 5), id="(2, 3, 4, 5)"),
]

ORDER_DICT = {"F": np.asfortranarray, "C": np.ascontiguousarray}


class DummyEstimatorWithTableConversions:

    @supports_queue
    def fit(self, X, y=None, queue=None):
        if not backend.is_dpc:
            raise RuntimeError("Table conversions should be done with DPC backend.")

        xp = X.__array_namespace__()
        dbscan = DBSCAN()
        types = [xp.float32, xp.float64]
        if get_dtype(X) not in types:
            X = xp.astype(X, dtype=xp.float64)
        dtype = get_dtype(X)
        params = dbscan._get_onedal_params(dtype)
        X_table = to_table(X)
        # TODO:
        # check other candidates for the dummy base oneDAL func.
        # oneDAL backend func is needed to check result table checks.
        result = dbscan.compute(params, X_table, to_table(None))
        result_responses_table = result.responses
        result_responses_df = from_table(result_responses_table, like=X)
        return X_table, result_responses_table, result_responses_df


class _OnlyDLTensor:
    """This is a temporary class to force use of the '__dlpack__' logic branch
    in `to_table` as `__dlpack__` conversion is lower priority by design.
    dpctl data with CPU SyclQueues are shown as on KDLOneAPI devices, which serve
    to test the SYCL device support in `__dlpack__` logic without GPU hardware.
    This takes inspiration from sklearn's `_NotAnArray`."""

    def __init__(self, data):
        self.data = data

    def __dlpack__(self):
        return self.data.__dlpack__()


def _to_table_supported(array):
    """This function provides a quick and easy way to determine characteristics
    or behaviors of the to_table function.  For example, returned errors are
    tested and are firstly dependent if they are of a proper array type.  This is
    pertinent for circumstances such as direct use of other dataframe types (e.g.
    Pandas)."""
    return (
        isinstance(array, np.ndarray)
        or hasattr(array, "__sycl_usm_ndarray_interface__")
        or hasattr(array, "__dlpack__")
        or sp.issparse(array)
    )


def _test_input_format_c_contiguous_numpy(queue, dtype):
    rng = np.random.RandomState(0)
    x_default = np.array(5 * rng.random_sample((10, 4)), dtype=dtype)

    x_numpy = np.asanyarray(x_default, dtype=dtype, order="C")
    assert x_numpy.flags.c_contiguous
    assert not x_numpy.flags.f_contiguous
    assert not x_numpy.flags.fnc

    expected = linear_kernel(x_default, queue=queue)
    result = linear_kernel(x_numpy, queue=queue)
    assert_allclose(expected, result)


@pytest.mark.parametrize("queue", get_queues())
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_input_format_c_contiguous_numpy(queue, dtype):
    _test_input_format_c_contiguous_numpy(queue, dtype)


def _test_input_format_f_contiguous_numpy(queue, dtype):
    rng = np.random.RandomState(0)
    x_default = np.array(5 * rng.random_sample((10, 4)), dtype=dtype)

    x_numpy = np.asanyarray(x_default, dtype=dtype, order="F")
    assert not x_numpy.flags.c_contiguous
    assert x_numpy.flags.f_contiguous
    assert x_numpy.flags.fnc

    expected = linear_kernel(x_default, queue=queue)
    result = linear_kernel(x_numpy, queue=queue)
    assert_allclose(expected, result)


@pytest.mark.parametrize("queue", get_queues())
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_input_format_f_contiguous_numpy(queue, dtype):
    _test_input_format_f_contiguous_numpy(queue, dtype)


def _test_input_format_c_not_contiguous_numpy(queue, dtype):
    rng = np.random.RandomState(0)
    x_default = np.array(5 * rng.random_sample((10, 4)), dtype=dtype)

    dummy_data = np.insert(x_default, range(1, x_default.shape[1]), 8, axis=1)
    x_numpy = dummy_data[:, ::2]

    assert_allclose(x_numpy, x_default)

    assert not x_numpy.flags.c_contiguous
    assert not x_numpy.flags.f_contiguous
    assert not x_numpy.flags.fnc

    expected = linear_kernel(x_default, queue=queue)
    result = linear_kernel(x_numpy, queue=queue)
    assert_allclose(expected, result)


@pytest.mark.parametrize("queue", get_queues())
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_input_format_c_not_contiguous_numpy(queue, dtype):
    _test_input_format_c_not_contiguous_numpy(queue, dtype)


def _test_conversion_to_table(dtype):
    np.random.seed()
    if dtype in [np.int32, np.int64]:
        x = np.random.randint(0, 10, (15, 3), dtype=dtype)
    else:
        x = np.random.uniform(-2, 2, (18, 6)).astype(dtype)
    x_table = to_table(x)
    x2 = from_table(x_table)
    assert x.dtype == x2.dtype
    assert np.array_equal(x, x2)


@pytest.mark.parametrize("dtype", [np.int32, np.int64, np.float32, np.float64])
def test_conversion_to_table(dtype):
    _test_conversion_to_table(dtype)


@pytest.mark.skipif(
    not dpctl_available,
    reason="dpctl is required for checks.",
)
@pytest.mark.skipif(
    not backend.is_dpc,
    reason="__sycl_usm_array_interface__ support requires DPC backend.",
)
@pytest.mark.parametrize("dataframe,queue", get_dataframes_and_queues("dpnp", "cpu,gpu"))
@pytest.mark.parametrize("order", ["C", "F"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.int32, np.int64])
def test_input_zero_copy_sycl_usm(dataframe, queue, order, dtype):
    """Checking that values ​​representing USM allocations `__sycl_usm_array_interface__`
    are preserved during conversion to onedal table.
    """
    rng = np.random.RandomState(0)
    X_np = np.array(5 * rng.random_sample((10, 59)), dtype=dtype)

    X_np = np.asanyarray(X_np, dtype=dtype, order=order)

    X_dp = _convert_to_dataframe(X_np, sycl_queue=queue, target_df=dataframe)

    X_table = to_table(X_dp)
    _assert_sua_iface_fields(X_dp, X_table)

    X_dp_from_table = from_table(X_table, like=X_dp)
    _assert_sua_iface_fields(X_table, X_dp_from_table)
    _assert_tensor_attr(X_dp, X_dp_from_table, order)


@pytest.mark.skipif(
    not dpctl_available,
    reason="dpctl is required for checks.",
)
@pytest.mark.skipif(
    not backend.is_dpc,
    reason="__sycl_usm_array_interface__ support requires DPC backend.",
)
@pytest.mark.parametrize("dataframe,queue", get_dataframes_and_queues("dpnp", "cpu,gpu"))
@pytest.mark.parametrize(
    "slicer",
    [
        pytest.param(np.s_[3:], id="rows"),
        pytest.param(np.s_[2:8], id="row_range"),
        pytest.param(np.s_[::2], id="row_step"),
        pytest.param(np.s_[:, 1:4], id="cols"),
        pytest.param(np.s_[:, 2:3], id="single_col"),
        pytest.param(np.s_[2:8, 1:4], id="row_and_col"),
    ],
)
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_sliced_view_offset_sycl_usm(dataframe, queue, slicer, dtype):
    """A sliced view keeps the base allocation pointer in
    `__sycl_usm_array_interface__['data'][0]` and encodes its start via the
    `offset` field. The table conversion must apply that offset, otherwise the
    view reads from row 0 (regression test for the SUA offset bug). Non-unit
    steps and column subsets additionally exercise non-contiguous views.
    """
    X_np = np.arange(50, dtype=dtype).reshape(10, 5)
    X_dp = _convert_to_dataframe(X_np, sycl_queue=queue, target_df=dataframe)

    X_view = X_dp[slicer]
    X_roundtrip = from_table(to_table(X_view), like=X_dp)

    assert_allclose(_as_numpy(X_roundtrip), X_np[slicer])


@pytest.mark.skipif(
    not dpctl_available,
    reason="dpctl is required for checks.",
)
@pytest.mark.skipif(
    not backend.is_dpc,
    reason="__sycl_usm_array_interface__ support requires DPC backend.",
)
@pytest.mark.parametrize("dataframe,queue", get_dataframes_and_queues("dpnp", "cpu,gpu"))
@pytest.mark.parametrize("order", ["F", "C"])
@pytest.mark.parametrize("data_shape", data_shapes)
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_table_conversions_sycl_usm(dataframe, queue, order, data_shape, dtype):
    """Checking that values ​​representing USM allocations `__sycl_usm_array_interface__`
    are preserved during conversion to onedal table and from onedal table to
    sycl usm array dataformat.
    """
    rng = np.random.RandomState(0)
    X = np.array(5 * rng.random_sample(data_shape), dtype=dtype)

    X = ORDER_DICT[order](X)

    X = _convert_to_dataframe(X, sycl_queue=queue, target_df=dataframe)
    alg = DummyEstimatorWithTableConversions()
    X_table, result_responses_table, result_responses_df = alg.fit(X)

    for obj in [X_table, result_responses_df, X]:
        assert hasattr(obj, "__sycl_usm_array_interface__"), f"{obj} has no SUA interface"

    assert (
        hasattr(result_responses_table, "__sycl_usm_array_interface__")
        != queue.sycl_device.is_cpu
    )
    _assert_sua_iface_fields(X, X_table)

    # Work around for saving compute-follows-data execution
    # for CPU sycl context requires cause additional memory
    # allocation using the same queue.
    skip_data_0 = True if queue.sycl_device.is_cpu else False
    # Onedal return table's syclobj is empty for CPU inputs.
    skip_syclobj = True if queue.sycl_device.is_cpu else False
    # TODO:
    # investigate why __sycl_usm_array_interface__["data"][1] is changed
    # after conversion from onedal table to sua array.
    # Test is not turned off because of this. Only check is skipped.
    skip_data_1 = True
    if not queue.sycl_device.is_cpu:
        _assert_sua_iface_fields(
            result_responses_df,
            result_responses_table,
            skip_data_0=skip_data_0,
            skip_data_1=skip_data_1,
            skip_syclobj=skip_syclobj,
        )
    assert X.sycl_queue == result_responses_df.sycl_queue
    if order == "F":
        assert X.flags.f_contiguous == result_responses_df.flags.f_contiguous
    else:
        assert X.flags.c_contiguous == result_responses_df.flags.c_contiguous
    # 1D output expected to have the same c_contiguous and f_contiguous flag values.
    assert (
        result_responses_df.flags.c_contiguous == result_responses_df.flags.f_contiguous
    )


@pytest.mark.parametrize(
    "dataframe,queue", get_dataframes_and_queues("numpy,dpnp,array_api", "cpu,gpu")
)
@pytest.mark.parametrize("data_shape", unsupported_data_shapes)
def test_interop_invalid_shape(dataframe, queue, data_shape):
    X = np.zeros(data_shape)
    X = _convert_to_dataframe(X, sycl_queue=queue, target_df=dataframe)

    expected_err_msg = r"Input array has wrong dimensionality \(must be 2d\)."
    if dataframe == "dpnp":
        expected_err_msg = (
            "Unable to convert from SUA interface: only 1D & 2D tensors are allowed"
        )
    with pytest.raises(ValueError, match=expected_err_msg):
        to_table(X)


@pytest.mark.parametrize(
    "dataframe,queue", get_dataframes_and_queues("dpnp,array_api", "cpu,gpu")
)
@pytest.mark.parametrize(
    "dtype",
    [
        pytest.param(np.uint16, id=np.dtype(np.uint16).name),
        pytest.param(np.uint32, id=np.dtype(np.uint32).name),
        pytest.param(np.uint64, id=np.dtype(np.uint64).name),
    ],
)
def test_interop_unsupported_dtypes(dataframe, queue, dtype):
    # sua iface interobility supported only for oneDAL supported dtypes
    # for input data: int32, int64, float32, float64.
    # Checking some common dtypes supported by dpnp for exception raise.
    X = np.zeros((10, 20), dtype=dtype)
    X = _convert_to_dataframe(X, sycl_queue=queue, target_df=dataframe)
    expected_err_msg = r"Found unsupported (array|tensor) type"

    with pytest.raises(TypeError, match=expected_err_msg):
        to_table(X)


@pytest.mark.parametrize(
    "dataframe,queue", get_dataframes_and_queues("numpy,dpnp", "cpu,gpu")
)
def test_to_table_non_contiguous_input(dataframe, queue):
    if dataframe == "dpnp" and not backend.is_dpc:
        pytest.skip("__sycl_usm_array_interface__ support requires DPC backend.")
    X, _ = np.mgrid[:10, :10]
    X = _convert_to_dataframe(X, sycl_queue=queue, target_df=dataframe)
    X = X[:, :3]
    assert not X.flags.c_contiguous and not X.flags.f_contiguous
    X_t = to_table(X)
    assert X_t and X_t.shape == (10, 3) and X_t.has_data


@pytest.mark.skipif(
    backend.is_dpc,
    reason="Required check should be done if no DPC backend.",
)
@pytest.mark.parametrize("dataframe,queue", get_dataframes_and_queues("dpnp", "cpu,gpu"))
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_interop_if_no_dpc_backend_sycl_usm(dataframe, queue, dtype):
    X = np.zeros((10, 20), dtype=dtype)
    X = _convert_to_dataframe(X, sycl_queue=queue, target_df=dataframe)

    expected_err_msg = "SYCL usm array conversion to table requires the DPC backend"
    with pytest.raises(RuntimeError, match=expected_err_msg):
        to_table(X)


def _test_low_precision_gpu_conversion(dtype, sparse, dataframe):
    # Use a dummy queue as fp32 hardware is not in public testing

    class DummySyclQueue:
        """This class is designed to act like dpctl.SyclQueue
        to force dtype conversion"""

        class DummySyclDevice:
            has_aspect_fp64 = False

        sycl_device = DummySyclDevice()

    queue = DummySyclQueue()

    if sparse:
        X = sp.random(100, 100, format="csr", dtype=dtype)
    else:
        X = _convert_to_dataframe(
            np.random.rand(100, 100).astype(dtype), target_df=dataframe
        )

    if dtype == np.float64:
        with pytest.warns(
            RuntimeWarning,
            match="Data will be converted into float32 from float64 because device does not support it",
        ):
            X_table = to_table(X, queue=queue)
    else:
        X_table = to_table(X, queue=queue)

    assert X_table.dtype == np.float32
    if dtype == np.float32 and not sparse:
        assert_allclose(X, from_table(X_table))


@pytest.mark.skipif(
    not backend.is_dpc, reason="Requires DPC backend for dtype conversion"
)
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("sparse", [True, False])
def test_low_precision_gpu_conversion_numpy(dtype, sparse):
    _test_low_precision_gpu_conversion(dtype, sparse, "numpy")


@pytest.mark.skipif(
    not backend.is_dpc or "array_api" not in array_api_modules,
    reason="Requires DPC backend and array_api_strict for the test",
)
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_low_precision_gpu_conversion_array_api(dtype):
    _test_low_precision_gpu_conversion(dtype, False, "array_api")


@pytest.mark.parametrize("X", [None, 5, "test", True, [], np.pi, lambda: None])
@pytest.mark.parametrize("queue", get_queues())
def test_non_array(X, queue):
    # Verify that to and from table doesn't raise errors
    # no guarantee is made about type or content
    error = ValueError
    err_str = ""

    xp = X.__array_namespace__() if hasattr(X, "__array_namespace__") else np
    types = [xp.float64, xp.float32, xp.int64, xp.int32]

    if np.isscalar(X):
        if np.atleast_2d(X).dtype not in types:
            error = TypeError
            err_str = r"Found unsupported array type"
    elif _to_table_supported(X):
        if X.dtype not in types:
            error = TypeError
            err_str = r"Found unsupported (array|tensor) type"
        if 0 in X.shape:
            # not set to a consistent string between the various conversions
            err_str = r".*"
    elif X is not None:
        err_str = r"\[convert_to_table\] Not available input format for convert Python object to onedal table."

    if err_str:
        with pytest.raises(error, match=err_str):
            to_table(X)
    else:
        X_table = to_table(X, queue=queue)
        from_table(X_table)


@pytest.mark.skipif(
    not backend.is_dpc, reason="Requires DPC backend for dtype conversion"
)
@pytest.mark.parametrize("X", [None, 5, "test", True, [], np.pi, lambda: None])
def test_low_precision_non_array_numpy(X):
    # Use a dummy queue as fp32 hardware is not in public testing

    class DummySyclQueue:
        """This class is designed to act like dpctl.SyclQueue
        to force dtype conversion"""

        class DummySyclDevice:
            has_aspect_fp64 = False

        sycl_device = DummySyclDevice()

    queue = DummySyclQueue()
    test_non_array(X, queue)


@pytest.mark.parametrize("X", [5, True, np.pi])
def test_basic_ndarray_types_numpy(X):
    # Verify that the various supported basic types can go in and out of tables
    test_non_array(np.asarray(X), None)


@pytest.mark.parametrize("dataframe,queue", get_dataframes_and_queues("numpy", "cpu,gpu"))
@pytest.mark.parametrize("can_copy", [True, False])
def test_to_table_non_contiguous_input_dlpack(dataframe, queue, can_copy):
    X, _ = np.mgrid[:10, :10]
    X_df = _convert_to_dataframe(X, sycl_queue=queue, dataframe=dataframe)
    if not hasattr(X_df, "__dlpack__"):
        pytest.skip("underlying array doesn't support dlpack")

    X_tens = _OnlyDLTensor(X_df[:, :3])

    # give the _OnlyDLTensor the ability to copy
    if can_copy:
        X_tens.copy = lambda: _OnlyDLTensor(
            X_tens.data.__array_namespace__().copy(X_tens.data)
            if hasattr(X_tens.data, "__array_namespace__")
            else X_tens.data.copy()
        )
        X_table = to_table(X_tens)
        X_out = from_table(X_table)
        assert_allclose(X[:, :3], X_out)
    else:
        with pytest.raises(RuntimeError, match="Wrong strides"):
            to_table(X_tens)


@pytest.mark.parametrize("dataframe,queue", get_dataframes_and_queues("numpy", "cpu,gpu"))
@pytest.mark.parametrize("order", ["F", "C"])
@pytest.mark.parametrize("data_shape", data_shapes)
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_table_conversions_dlpack(dataframe, queue, order, data_shape, dtype):
    """Test if __dlpack__ data can be properly consumed when only __dlpack__ attribute is exposed.
    This tests kDLOneAPI devices as well as kDLCPU devices
    """
    rng = np.random.RandomState(0)
    X = np.array(5 * rng.random_sample(data_shape), dtype=dtype)

    X = ORDER_DICT[order](X)

    X_df = _convert_to_dataframe(X, sycl_queue=queue, target_df=dataframe)
    X_tens = _OnlyDLTensor(X_df)

    X_table = to_table(X_tens)
    X_out = from_table(X_table)
    print(X_table.shape, X_tens.data.shape)
    # oneDAL table construction sets 1d arrays to 2d arrays with 1 col
    # this is counter the numpy strategy, and requires numpy's squeeze
    assert_allclose(np.squeeze(X), np.squeeze(X_out))


@pytest.mark.parametrize(
    "dataframe,queue", get_dataframes_and_queues("numpy,array_api", "cpu,gpu")
)
@pytest.mark.parametrize("order", ["F", "C"])
@pytest.mark.parametrize("data_shape", data_shapes)
@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.int32, np.int64])
def test_table___dlpack__(dataframe, queue, order, data_shape, dtype):
    """Test if __dlpack__ attribute can be properly consumed by other frameworks
    This tests kDLOneAPI devices as well as kDLCPU devices.
    """
    rng = np.random.RandomState(0)
    X = np.array(5 * rng.random_sample(data_shape), dtype=dtype)

    X = ORDER_DICT[order](X)

    X_df = _convert_to_dataframe(X, sycl_queue=queue, target_df=dataframe)

    X_table = to_table(X_df)
    if hasattr(X_df, "__dlpack_device__"):
        assert X_df.__dlpack_device__() == X_table.__dlpack_device__()

    if xp := getattr(X_df, "__array_namespace__", lambda: None)():
        X_out = xp.from_dlpack(X_table)
        X_temp = xp.asnumpy(X_out) if hasattr(xp, "asnumpy") else np.asarray(X)
        if X_temp.dtype == X.dtype:
            assert_array_equal(np.squeeze(X_temp), np.squeeze(X))
        else:
            assert_allclose(np.squeeze(X_temp), np.squeeze(X))
    else:
        # only some numpy versions support array_api and from_dlpack
        pytest.skip(f"{dataframe} does not have an __array_namespace__ attribute")

    # test capsule deletion, should have no impact on underlying memory
    # important for testing ``dlpack::free_capsule``
    capsule = X_table.__dlpack__()
    assert_allclose(np.squeeze(from_table(X_table)), np.squeeze(X))
    del capsule
    gc.collect()
    assert_allclose(np.squeeze(from_table(X_table)), np.squeeze(X))


@pytest.mark.skipif(
    not hasattr(np, "from_dlpack"), reason="no dlpack support in installed numpy"
)
@pytest.mark.parametrize("dataframe,queue", get_dataframes_and_queues("dpnp", "cpu,gpu"))
@pytest.mark.parametrize("order", ["F", "C"])
@pytest.mark.parametrize("data_shape", data_shapes)
@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.int32, np.int64])
def test_table_convert_to_host_dlpack(dataframe, queue, order, data_shape, dtype):
    """Test if __dlpack__ attribute can be properly consumed by moving data
    to host from a SYCL device.
    """
    rng = np.random.RandomState(0)
    X = np.array(5 * rng.random_sample(data_shape), dtype=dtype)

    X = ORDER_DICT[order](X)

    X_df = _convert_to_dataframe(X, sycl_queue=queue, target_df=dataframe)

    X_table = to_table(X_df)
    # verify that it is on a kDLOneAPI device
    assert X_df.__dlpack_device__() == X_table.__dlpack_device__()

    # extract to numpy (which should move to host)
    try:
        X_out = np.from_dlpack(X_table)
    except (RuntimeError, BufferError) as e:
        if "Unsupported device in DLTensor." in str(e):
            pytest.skip("Numpy version cannot request device conversion")
        else:
            raise e
    assert X_out.__dlpack_device__() != X_table.__dlpack_device__()

    if X_out.dtype == X.dtype:
        assert_array_equal(np.squeeze(X_out), np.squeeze(X))
    else:
        assert_allclose(np.squeeze(X_out), np.squeeze(X))

    # verify that table immutability is gone and copy behavior has been followed
    assert X_out.flags.writeable


@pytest.mark.parametrize("queue", get_queues("gpu"))
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_return_type_constructor_array_api_host_from_gpu_table(queue, dtype):
    """array_api_strict devices are host-only, but a global GPU queue can still
    cause oneDAL to produce a SYCL-device table for such inputs. Converting that
    table back via ``return_type_constructor`` must transfer it to host rather
    than raising (array_api_strict's ``from_dlpack`` does not forward the
    'device' argument to the exporter to request that transfer itself).
    """
    rng = np.random.RandomState(0)
    X = np.array(rng.random_sample((5, 3)), dtype=dtype)

    # table produced on a real SYCL/GPU queue
    X_table = to_table(X, queue=queue)

    # host-only array_api_strict "like" array, mirroring what sklearnex passes
    # when the estimator's input was array API but not on a SYCL device
    like = array_api_modules["array_api"].asarray(X)

    func = return_type_constructor(like)
    X_out = func(X_table)

    assert X_out.__dlpack_device__() == like.__dlpack_device__()
    assert_allclose(np.asarray(X_out), X)


@pytest.mark.skipif(_dpc_backend is None, reason="Functionality requires DPC module")
@pytest.mark.parametrize("queue", get_queues())
def test_table_writable_dlpack(queue):
    """Test if __dlpack__ attribute can be properly consumed by moving data
    to host from a SYCL device.
    """
    xp = pytest.importorskip("dpnp")
    X = xp.eye(5, 8, dtype=xp.float32, device=queue)
    X.flags["W"] = False
    X_table = to_table(X)

    cpu_device = (backend.kDLCPU, 0)
    # verify that it is on a kDLOneAPI device
    assert X.__dlpack_device__() == X_table.__dlpack_device__()
    assert X_table.__dlpack_device__() != cpu_device

    # verify move to host
    X_table.__dlpack__(dl_device=cpu_device)
    # verify error is raised when copy=False
    with pytest.raises(BufferError, match="Cannot transfer data to requested device"):
        X_table.__dlpack__(dl_device=cpu_device, copy=False)

    for copy_bool in [True, False]:
        X_out = xp.from_dlpack(X_table, copy=copy_bool)
        # verify that table immutability is gone and copy behavior has been followed
        assert X_out.flags["W"] is copy_bool


@pytest.mark.skipif(
    not _package_check_version("2.0", np.__version__),
    reason="Array API functionality requires more recent version of NumPy.",
)
def test_nonwriteable_arrays():
    x = np.arange(10)
    x.flags.writeable = False
    x = array_api_strict.asarray(x)

    x_tbl = to_table(x)
    x_converted = from_table(x_tbl)
    x_converted = np.asarray(x_converted).reshape(-1)

    np.testing.assert_array_equal(x_converted, x)


# The widths the conversion reads in place, as a widening loop per width and
# signedness.
CSR_INDEX_DTYPES = [np.int32, np.uint32, np.int64, np.uint64]

# Narrower index dtypes, which scipy does not produce on construction but does
# permit afterwards, since `indices` and `indptr` are plain attributes. These take
# the cast fallback instead of a loop of their own.
CSR_CAST_INDEX_DTYPES = [np.int16, np.uint16]


def _reinterpret_index_array(indices, index_dtype, layout):
    """Return the same index values in a different buffer representation."""
    typed = indices.astype(index_dtype)
    if layout == "contiguous":
        return typed
    if layout == "strided":
        # A two-element step. The elements stay aligned for their own dtype, so
        # this exercises the general typed loop rather than the byte-wise one.
        view = np.repeat(typed, 2)[::2]
        assert view.strides[0] == 2 * typed.itemsize
        assert view.flags.aligned
        return view
    if layout == "negative":
        # A negative stride, which selects a different loop from the unit-stride
        # case and so needs its own coverage.
        #
        # The two reversals are not about the conversion, which walks a negative
        # stride perfectly well - they are about handing it the *same* index
        # sequence as every other layout here. A plain ``typed[::-1]`` is also a
        # negative-stride view, but of the values in reverse order, which is a
        # different matrix: the per-column sums this asserts against would no
        # longer match, and reversed ``indptr`` is not even a valid CSR structure.
        # Storing the values backwards and then stepping backwards over them
        # cancels out, leaving the original order behind a negative stride.
        stored_backwards = typed[::-1].copy()
        view = stored_backwards[::-1]
        assert view.strides[0] == -typed.itemsize
        assert view.flags.aligned
        assert_array_equal(view, typed)
        return view
    if layout == "readonly":
        typed.flags.writeable = False
        return typed
    if layout == "byteswapped":
        return typed.astype(typed.dtype.newbyteorder("S"))
    raise AssertionError(f"unhandled layout {layout}")


@pytest.mark.parametrize("index_dtype", CSR_INDEX_DTYPES + CSR_CAST_INDEX_DTYPES)
@pytest.mark.parametrize(
    "layout", ["contiguous", "strided", "negative", "readonly", "byteswapped"]
)
def test_csr_index_representations_are_equivalent(index_dtype, layout):
    """Every index dtype, stride and byte order must convert to the same table.

    The conversion reads the caller's index buffers in whatever integer dtype
    and stride they arrive in, rather than casting them to a fixed dtype first,
    so each parameter here selects a different code path: a widening loop per
    width and signedness, a strided variant of each, and a fallback through
    numpy's own cast for the cases the loops will not read - a byte order they
    cannot load, or a width narrower than the ones they implement.

    Per-column sums are the observable. They catch a misread of ``indices``
    directly, and a misread of ``indptr`` too, because the row boundaries decide
    which entries are visited at all.
    """
    X = sp.random(64, 16, density=0.2, format="csr", dtype=np.float64, random_state=0)
    X.sort_indices()
    expected = np.asarray(X.sum(axis=0)).reshape(-1)

    reinterpreted = X.copy()
    reinterpreted.indices = _reinterpret_index_array(X.indices, index_dtype, layout)
    reinterpreted.indptr = _reinterpret_index_array(X.indptr, index_dtype, layout)
    # The conversion asks scipy whether the indices are sorted, and scipy answers
    # that by calling into its own C routines, which reject some of the dtypes
    # under test here ("unsupported data types in input" for uint64). Assert the
    # answer instead - the indices came from a sorted matrix above.
    reinterpreted.has_sorted_indices = True

    result = BasicStatistics(result_options="sum").fit(reinterpreted)

    assert_allclose(result.sum_, expected, rtol=0, atol=1e-9)


class csr_matrix(sp.csr_matrix):
    """CSR matrix that exposes deliberately unaligned index arrays for conversion."""

    def __getattribute__(self, name):
        if name == "indices":
            try:
                return object.__getattribute__(self, "_conversion_indices")
            except AttributeError:
                pass
        if name == "indptr":
            try:
                return object.__getattribute__(self, "_conversion_indptr")
            except AttributeError:
                pass
        if name == "has_sorted_indices":
            return True
        return super().__getattribute__(name)


def _unaligned_index_array(values, index_dtype):
    storage = bytearray(1 + values.size * np.dtype(index_dtype).itemsize)
    unaligned = np.frombuffer(storage, dtype=index_dtype, count=values.size, offset=1)
    unaligned[:] = values
    assert unaligned.strides == (unaligned.itemsize,)
    assert unaligned.ctypes.data % unaligned.dtype.alignment != 0
    return unaligned


@pytest.mark.parametrize("index_dtype", CSR_INDEX_DTYPES)
def test_csr_conversion_accepts_unaligned_unit_stride_indices(index_dtype):
    """Unaligned, unit-stride CSR indices are read without a typed C++ dereference.

    NumPy allows a unit-stride view to start at an odd byte, where reading
    through a pointer to the element type would be undefined. Such a buffer must
    therefore take the byte-wise fallback rather than the typed loops, and still
    convert correctly and without writing through the caller's arrays.
    """
    X = csr_matrix(
        (
            np.array([1.0, 10.0, 100.0, 1000.0, 10000.0]),
            np.array([0, 3, 1, 0, 2]),
            np.array([0, 2, 3, 5]),
        ),
        shape=(3, 4),
    )
    X._conversion_indices = _unaligned_index_array(
        sp.csr_matrix.__getattribute__(X, "indices"), index_dtype
    )
    X._conversion_indptr = _unaligned_index_array(
        sp.csr_matrix.__getattribute__(X, "indptr"), index_dtype
    )
    original_indices = X.indices.copy()
    original_indptr = X.indptr.copy()
    assert X.has_sorted_indices

    result = BasicStatistics(result_options="sum").fit(X)

    assert_allclose(result.sum_, [1001.0, 100.0, 10000.0, 10.0], rtol=0, atol=1e-9)
    assert_array_equal(X.indices, original_indices)
    assert_array_equal(X.indptr, original_indptr)


@pytest.mark.parametrize("index_dtype", CSR_INDEX_DTYPES)
def test_csr_conversion_accepts_zero_stride_indices(index_dtype):
    """Broadcast CSR indices are rebased after a single load."""
    X = csr_matrix(
        (
            np.array([1.0, 10.0, 100.0]),
            np.array([0, 0, 0]),
            np.array([0, 1, 2, 3]),
        ),
        shape=(3, 1),
    )
    X._conversion_indices = np.broadcast_to(np.array([0], dtype=index_dtype), X.nnz)
    assert X.indices.strides == (0,)
    assert X.indices.flags.aligned

    result = BasicStatistics(result_options="sum").fit(X)

    assert_allclose(result.sum_, [111.0], rtol=0, atol=1e-9)


@pytest.mark.parametrize("index_dtype", CSR_INDEX_DTYPES)
def test_csr_conversion_accepts_single_element_indices_with_odd_stride(index_dtype):
    """A one-element index array may carry a stride that is not a whole element.

    NumPy only folds the strides of dimensions holding more than one element into
    its alignment flag, so a one-element view reports itself as aligned while its
    stride is an arbitrary byte count. Only element zero is ever read, at the base
    pointer, but the conversion must not assume the byte stride divides the item
    size when it decides how to read the buffer.
    """
    itemsize = np.dtype(index_dtype).itemsize
    X = csr_matrix(
        (np.array([5.0]), np.array([0]), np.array([0, 1])),
        shape=(1, 1),
    )
    X._conversion_indices = np.lib.stride_tricks.as_strided(
        np.zeros(2, dtype=index_dtype), shape=(1,), strides=(itemsize + 1,)
    )
    assert X.indices.shape == (1,)
    assert X.indices.strides[0] % itemsize != 0
    assert X.indices.flags.aligned

    result = BasicStatistics(result_options="sum").fit(X)

    assert_allclose(result.sum_, [5.0], rtol=0, atol=1e-9)


@pytest.mark.parametrize("index_dtype", CSR_INDEX_DTYPES)
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_csr_conversion_does_not_modify_input(index_dtype, dtype):
    """The conversion rebases indices to one-based in its own buffers.

    It reads the caller's index arrays without copying them first, so this pins
    down that it does not write through them - including for uint64 indices,
    where no dtype cast forces a copy on the way in.
    """
    X = sp.random(64, 32, density=0.1, format="csr", dtype=dtype, random_state=0)
    X.indices = X.indices.astype(index_dtype)
    X.indptr = X.indptr.astype(index_dtype)
    expected_indices = X.indices.copy()
    expected_indptr = X.indptr.copy()
    expected_data = X.data.copy()

    X_table = to_table(X)

    np.testing.assert_array_equal(X.indices, expected_indices)
    np.testing.assert_array_equal(X.indptr, expected_indptr)
    np.testing.assert_array_equal(X.data, expected_data)

    # The data buffer is borrowed rather than copied, so the input must also
    # survive the table outliving this statement.
    del X_table
    np.testing.assert_array_equal(X.data, expected_data)


@pytest.mark.parametrize("index_dtype", CSR_CAST_INDEX_DTYPES)
def test_csr_indices_retyped_after_construction(index_dtype):
    """Index dtypes scipy accepts only after construction must convert correctly.

    ``scipy.sparse`` builds ``indices`` and ``indptr`` as int32 or int64, but they
    are plain attributes, so a caller can replace them with a narrower dtype
    afterwards and scipy keeps operating on the matrix. Such widths have no loop
    of their own here - they take the cast fallback - so this checks the values
    that come out, against scipy computing on the same retyped matrix.
    """
    X = sp.random(100, 50, density=0.1, format="csr", dtype=np.float64, random_state=0)
    X.sort_indices()
    expected = np.asarray(X.sum(axis=0)).reshape(-1)

    X.indices = X.indices.astype(index_dtype)
    X.indptr = X.indptr.astype(index_dtype)
    assert X.indices.dtype == index_dtype
    assert X.indptr.dtype == index_dtype
    # scipy answers this by calling into routines that reject narrow index
    # dtypes, and the matrix came from a sorted one above.
    X.has_sorted_indices = True

    result = BasicStatistics(result_options="sum").fit(X)

    assert_allclose(result.sum_, expected, rtol=0, atol=1e-9)


@pytest.mark.skipif(not torch_available, reason="Test about pytorch which is unavailable")
def test_torch_non_contiguous():
    x = torch.arange(24, dtype=torch.float32, device="cpu").reshape(4, 6)[:, ::2]
    tbl = to_table(x)
    x_roundtrip = from_table(tbl)
    np.testing.assert_array_equal(
        x_roundtrip, np.arange(24).reshape(4, 6)[:, ::2].astype(np.float32)
    )


@pytest.mark.skipif(not torch_available, reason="Test about pytorch which is unavailable")
def test_torch_strided_singlerow():
    x = torch.arange(12, dtype=torch.float32, device="cpu").reshape(2, 6)[::2, :3]
    tbl = to_table(x)
    x_roundtrip = from_table(tbl)
    np.testing.assert_array_equal(x_roundtrip, np.array([[0, 1, 2]]))
