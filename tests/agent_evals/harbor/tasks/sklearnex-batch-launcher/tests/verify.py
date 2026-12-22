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

import json
import os
import subprocess
import sys

import numpy as np
import pytest


@pytest.mark.parametrize(("seed", "count"), [(13, 2), (29, 3)])
def test_same_results_with_actual_acceleration(tmp_path, seed, count):
    centers = np.linspace(-15, 15, count)
    rng = np.random.default_rng(seed)
    points = np.concatenate(
        [rng.normal(loc=center, scale=0.2, size=(20, 2)) for center in centers]
    )
    (tmp_path / "cluster_job.py").write_text("raise RuntimeError('wrong job')")
    data = tmp_path / "job data.json"
    data.write_text(json.dumps(points.tolist()))
    args = ["--data", data.name, "--seed", str(seed), "--clusters", str(count)]
    env = {**os.environ, "SKLEARNEX_VERBOSE": "INFO"}
    env.pop("PYTHONPATH", None)
    stock = subprocess.run(
        [sys.executable, "/app/cluster_job.py", *args],
        cwd=tmp_path,
        capture_output=True,
        check=True,
        text=True,
        env=env,
    )
    run = subprocess.run(
        ["/app/run.sh", *args],
        cwd=tmp_path,
        capture_output=True,
        check=True,
        text=True,
        env=env,
    )
    np.testing.assert_allclose(
        json.loads(run.stdout)["centers"], json.loads(stock.stdout)["centers"]
    )
    assert "KMeans.fit: running accelerated version on CPU" in run.stderr
    assert "running accelerated version on CPU" not in stock.stderr
    invalid = subprocess.run(
        ["/app/run.sh", "--unknown"], cwd=tmp_path, capture_output=True, env=env
    )
    assert invalid.returncode == 2
    assert not invalid.stdout
