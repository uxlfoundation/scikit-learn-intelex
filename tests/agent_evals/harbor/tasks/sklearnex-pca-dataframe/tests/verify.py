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
import pandas as pd
import pytest
from features import fit_and_project
from sklearn import get_config
from sklearn.decomposition import PCA


@pytest.mark.parametrize(("seed", "components"), [(152, 2), (804, 3)])
def test_dataframe_keeps_schema_and_index(caplog, seed, components):
    rng = np.random.default_rng(seed)
    columns = list("abcd")
    scale = np.array([1.0, 1.8, 5.0, 9.0])
    train = pd.DataFrame(
        rng.normal(size=(41, 4)) * scale,
        columns=columns,
        index=[f"train-{i * 12}" for i in range(41)],
    )
    score = pd.DataFrame(
        rng.normal(size=(7, 4)) * scale,
        columns=columns,
        index=[f"score-{i * 5}" for i in range(7)],
    )
    reference = PCA(n_components=components, svd_solver="full").fit(train)
    original_config = get_config()
    with caplog.at_level(logging.INFO, logger="sklearnex"):
        fit_out, score_out = fit_and_project(train, score, components)
    assert get_config() == original_config
    assert type(PCA(n_components=1).fit_transform(train)) is np.ndarray
    names = reference.get_feature_names_out().tolist()
    for raw, values in [(train, fit_out), (score, score_out)]:
        assert isinstance(values, pd.DataFrame)
        assert values.columns.tolist() == names
        pd.testing.assert_index_equal(values.index, raw.index)
    want = np.vstack([reference.transform(train), reference.transform(score)])
    got = np.vstack([np.asarray(fit_out), np.asarray(score_out)])
    signs = np.sign((got * want).sum(axis=0))
    np.testing.assert_allclose(got * signs, want, atol=1e-8)
    run_messages = [record.getMessage() for record in caplog.records]
    assert any(
        "PCA.fit" in message and "running accelerated" in message
        for message in run_messages
    ), run_messages
    assert any(
        "PCA.transform:" in message and "running accelerated" in message
        for message in run_messages
    ), run_messages
