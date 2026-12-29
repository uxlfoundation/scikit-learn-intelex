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

import logging

import numpy as np
import pytest
from retrieval import query_neighbors
from sklearn.neighbors import NearestNeighbors


@pytest.mark.parametrize(
    ("seed", "dtype", "k"), [(30, np.float32, 3), (206, np.float64, 6)]
)
@pytest.mark.parametrize("metric", ["euclidean", "correlation"])
def test_metric_matches_contract(caplog, seed, dtype, k, metric):
    rng = np.random.default_rng(seed)
    catalog = (
        rng.normal(size=(37, 8)).astype(dtype)
        * np.linspace(0.2, 4.0, 37, dtype=dtype)[:, None]
    )
    queries = rng.normal(size=(9, 8)).astype(dtype)
    expected = NearestNeighbors(n_neighbors=k, metric=metric, algorithm="brute").fit(
        catalog
    )
    expect_distances, expect_indices = expected.kneighbors(queries)
    with caplog.at_level(logging.INFO, logger="sklearnex"):
        distances, indices = query_neighbors(catalog, queries, k, metric)
    np.testing.assert_allclose(distances, expect_distances, atol=2e-6)
    np.testing.assert_array_equal(indices, expect_indices)
    messages = [record.getMessage().lower() for record in caplog.records]
    backend = (
        "running accelerated version on cpu"
        if metric == "euclidean"
        else "fallback to original scikit-learn"
    )
    assert any(
        "nearestneighbors.fit:" in msg and backend in msg for msg in messages
    ), messages
