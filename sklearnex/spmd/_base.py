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


class SPMDEstimator:
    """Base class for SPMD estimators.

    SPMD estimators are distributed across MPI ranks and run on GPU only.
    Falling back to scikit-learn on CPU would compute each rank's shard
    independently, so the CPU backend is never used.
    """

    def _onedal_cpu_supported(self, method_name, *data):
        raise RuntimeError(
            f"Method {method_name} in {self.__class__.__name__} is not supported "
            "on CPU. SPMD estimators run on GPU only."
        )
