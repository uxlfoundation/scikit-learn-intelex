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

import subprocess
import sys

import joblib
import numpy as np
import pytest
from resume import predict_checkpoint
from sklearn.linear_model import LinearRegression

from sklearnex.linear_model import IncrementalLinearRegression


@pytest.mark.parametrize("seed", [19, 773])
def test_restart_preserves_accumulated_statistics(tmp_path, seed):
    rng = np.random.default_rng(seed)
    xs, ys = [], []
    coefs = rng.normal(size=(4, 2))
    checkpoint = tmp_path / "checkpoint.joblib"
    for i, count in enumerate((21, 2048, 17)):
        features = rng.normal(loc=2 * i, size=(count, 4))
        targets = features @ coefs + 2.0 * i + rng.normal(scale=0.2, size=(count, 2))
        xs.append(features)
        ys.append(targets)
        payload = tmp_path / "batch.npz"
        np.savez(payload, features=features, targets=targets)
        run = subprocess.run(
            [
                sys.executable,
                "-c",
                "import sys, numpy as np; from resume import update_checkpoint; "
                "d = np.load(sys.argv[2]); update_checkpoint(sys.argv[1], d['features'], d['targets'])",
                str(checkpoint),
                str(payload),
            ],
            capture_output=True,
            text=True,
        )
        assert run.returncode == 0, run.stderr
        payload.unlink()
        restored = joblib.load(checkpoint)
        assert isinstance(restored, IncrementalLinearRegression)
        assert restored.n_samples_seen_ == sum(len(batch) for batch in xs)
        if i == 0:
            initial_size = checkpoint.stat().st_size
        else:
            # Fixed-width statistics should stay small even after the large batch.
            assert checkpoint.stat().st_size < 2 * initial_size
    holdout = rng.normal(size=(12, 4))
    expected = LinearRegression().fit(np.vstack(xs), np.vstack(ys)).predict(holdout)
    np.testing.assert_allclose(
        predict_checkpoint(checkpoint, holdout), expected, atol=1e-8
    )
