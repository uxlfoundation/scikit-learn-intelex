# ===============================================================================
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
# ===============================================================================

import math
import numbers

# scikit-learn's names of the distances oneDAL computes, as oneDAL names them
_METRIC_ALIASES = {
    "euclidean": "euclidean",
    "l2": "euclidean",
    "manhattan": "manhattan",
    "l1": "manhattan",
    "cityblock": "manhattan",
    "chebyshev": "chebyshev",
    "infinity": "chebyshev",
    "minkowski": "minkowski",
    "p": "minkowski",
    "cosine": "cosine",
}

# oneDAL runs every Minkowski degree through 'pow' and rejects an infinite one
_MINKOWSKI_DEGREES = {1: "manhattan", 2: "euclidean", math.inf: "chebyshev"}


def _onedal_minkowski(p):
    """Map a Minkowski degree onto oneDAL's metric and degree.

    Parameters
    ----------
    p : object
        The degree of the Minkowski distance.

    Returns
    -------
    metric : tuple of (str, float) or None
        oneDAL's metric and Minkowski degree, or None when ``p`` is not a real
        number of at least 1, for which scikit-learn raises or warns.
    """
    if not isinstance(p, numbers.Real) or not p >= 1:
        return None
    if p in _MINKOWSKI_DEGREES:
        return _MINKOWSKI_DEGREES[p], 2.0
    return "minkowski", float(p)
