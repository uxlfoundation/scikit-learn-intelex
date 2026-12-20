# Copyright contributors to the oneDAL project
# SPDX-License-Identifier: Apache-2.0

import logging
from collections.abc import Iterator

import numpy as np
import pytest
from numpy.typing import NDArray
from projection import fit_projection

from sklearnex import is_patched_instance


def rows(
    sizes: tuple[int, ...], X: NDArray, caplog: pytest.LogCaptureFixture
) -> Iterator[NDArray]:
    """Yield batches and confirm work starts before the stream ends."""
    start = 0
    for index, size in enumerate(sizes):
        if index == len(sizes) - 1:
            assert any("IncrementalPCA.partial_fit:" in log for log in caplog.messages)
        yield X[start : start + size]
        start += size


@pytest.mark.parametrize("sizes", [(19, 24, 2), (1, 2, 17, 25)])
def test_projection_from_stream(
    sizes: tuple[int, ...], caplog: pytest.LogCaptureFixture
) -> None:
    """Compare the fitted subspace and sample count to a batch reference."""
    rng = np.random.default_rng(2026)
    latent = rng.normal(size=(sum(sizes), 3)) * np.array([5, 3, 2])
    X = latent @ rng.normal(size=(3, 12)) + rng.normal(scale=0.01, size=(sum(sizes), 12))
    test_X = X[:4] + 0.03

    with caplog.at_level(logging.INFO, logger="sklearnex"):
        model = fit_projection(rows(sizes, X, caplog), 3)
        transformed = model.transform(test_X)
    assert is_patched_instance(model)
    assert model.n_samples_seen_ == len(X)
    assert transformed.shape == (len(test_X), 3)
    updates = [
        line
        for line in caplog.messages
        if "IncrementalPCA.partial_fit:" in line
        and "running accelerated version on CPU" in line
    ]
    assert len(updates) >= 2

    _, _, basis = np.linalg.svd(X - X.mean(axis=0), full_matrices=False)
    reference = (test_X - X.mean(axis=0)) @ basis[:3].T @ basis[:3]
    projection = transformed @ model.components_
    np.testing.assert_allclose(projection, reference, atol=3e-3, rtol=3e-3)
