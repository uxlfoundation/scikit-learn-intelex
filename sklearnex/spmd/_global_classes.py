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

from typing import Any

import numpy as np
from sklearn.utils._array_api import get_namespace

from onedal._device_offload import _transfer_to_host


def _union_over_ranks(classes: np.ndarray) -> np.ndarray:
    """Compute the sorted union of ``classes`` over all MPI processes.

    Parameters
    ----------
    classes : numpy.ndarray of shape (n_classes,)
        Sorted unique labels of this process.

    Returns
    -------
    classes : numpy.ndarray of shape (n_global_classes,)
        Sorted unique labels of all processes.
    """
    try:
        from mpi4py import MPI
    except ImportError as e:
        raise ImportError(
            "mpi4py is required by SPMD classifiers to agree on the classes "
            "present across processes. Install it with 'pip install mpi4py'."
        ) from e
    return MPI.COMM_WORLD.allreduce(classes, op=np.union1d)


class GlobalClassesMixin:
    """Make SPMD classifiers use the union of the classes found on all processes."""

    def _sync_classes(self, classes: Any, y_encoded: Any = None) -> tuple[Any, Any]:
        """Replace local classes with the sorted union of classes on all processes.

        Parameters
        ----------
        classes : array of shape (n_classes,)
            Sorted unique labels of the local ``y``.

        y_encoded : array or None, default=None
            Local ``y`` encoded as indices into ``classes``.

        Returns
        -------
        classes : array of shape (n_global_classes,)
            Global classes, in the namespace and on the device of ``classes``.

        y_encoded : array or None
            ``y_encoded`` re-encoded as indices into the global classes.
        """
        # Only the small classes array goes through the host; 'y' stays on device.
        _, (local_classes,) = _transfer_to_host(classes)
        global_classes = _union_over_ranks(local_classes)

        if y_encoded is not None:
            xp_y, _ = get_namespace(y_encoded)

            local_to_global = xp_y.asarray(
                np.searchsorted(global_classes, local_classes),
                dtype=y_encoded.dtype,
                device=getattr(y_encoded, "device", None),
            )

            y_encoded = xp_y.reshape(
                xp_y.take(local_to_global, xp_y.reshape(y_encoded, (-1,))),
                y_encoded.shape,
            )

        xp, _ = get_namespace(classes)
        return (
            xp.asarray(global_classes, device=getattr(classes, "device", None)),
            y_encoded,
        )
