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
from segments import train_segments
from sklearn.cluster import KMeans

from sklearnex import is_patched_instance


@pytest.mark.parametrize(("seed", "clusters"), [(8, 2), (57, 3)])
@pytest.mark.parametrize("weighted", [False, True])
def test_objective_and_dispatch(caplog, seed, clusters, weighted):
    rng = np.random.default_rng(seed)
    data = np.vstack(
        [rng.normal(loc=10 * i, scale=0.4, size=(18, 3)) for i in range(clusters)]
    )
    centers = data.copy()
    weights = rng.uniform(0.2, 4.3, len(data)) if weighted else None
    prior_weights = weights.copy() if weighted else None
    expected = KMeans(n_clusters=clusters, random_state=seed, n_init=1).fit(
        data, sample_weight=weights
    )
    with caplog.at_level(logging.INFO, logger="sklearnex"):
        actual = train_segments(data, clusters, seed, weights)
    if not weighted:
        assert is_patched_instance(actual)
        messages = [record.getMessage() for record in caplog.records]
        assert any(
            "KMeans.fit:" in message and "running accelerated version on CPU" in message
            for message in messages
        ), messages
    np.testing.assert_allclose(actual.inertia_, expected.inertia_, rtol=1e-7)
    np.testing.assert_allclose(
        sorted(actual.cluster_centers_.tolist()),
        sorted(expected.cluster_centers_.tolist()),
        atol=1e-7,
    )
    anchor_points = centers[::4]
    probes = anchor_points + rng.normal(scale=0.1, size=anchor_points.shape)
    # Cluster labels can differ even when the assigned centers agree.
    np.testing.assert_allclose(
        actual.cluster_centers_[actual.predict(probes)],
        expected.cluster_centers_[expected.predict(probes)],
        atol=1e-7,
    )
    np.testing.assert_array_equal(data, centers)
    if weighted:
        np.testing.assert_array_equal(weights, prior_weights)
