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
import textwrap

import pytest


@pytest.mark.parametrize("fail_inner", [False, True])
def test_notebook_can_reuse_a_stock_kernel(fail_inner):
    code = textwrap.dedent("""
        import sys

        import numpy as np
        import sklearn
        import sklearn.neighbors
        import sklearn.utils.parallel
        from sklearnex import is_patched_instance

        stock_cls = sklearn.neighbors.KNeighborsClassifier
        stock_reg = sklearn.neighbors.KNeighborsRegressor
        stock_config = sklearn.config_context
        stock_joblib_config = sklearn.utils.parallel.get_config

        from notebook import accelerated_neighbors

        def check_accelerated():
            estimator = sklearn.neighbors.KNeighborsClassifier(n_neighbors=1)
            assert is_patched_instance(estimator)
            assert sklearn.neighbors.KNeighborsRegressor is stock_reg
            train = np.array([[0.0], [0.1], [8.0], [9.0]])
            estimator.fit(train, [0, 0, 1, 1])
            assert estimator.predict([[0.2], [8.5]]).tolist() == [0, 1]

        callback_failed = False
        try:
            with accelerated_neighbors():
                check_accelerated()
                with accelerated_neighbors():
                    check_accelerated()
                check_accelerated()
                if sys.argv[1] == "fail":
                    raise LookupError("cell failed")
        except LookupError as error:
            callback_failed = True
            assert str(error) == "cell failed"

        assert callback_failed == (sys.argv[1] == "fail")
        assert sklearn.neighbors.KNeighborsClassifier is stock_cls
        assert sklearn.neighbors.KNeighborsRegressor is stock_reg
        assert sklearn.config_context is stock_config
        assert sklearn.utils.parallel.get_config is stock_joblib_config
        """)
    run = subprocess.run(
        [sys.executable, "-c", code, "fail" if fail_inner else "ok"],
        capture_output=True,
        text=True,
    )
    assert run.returncode == 0, run.stderr
