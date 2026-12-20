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

FROM python:3.12-slim-bookworm

RUN python -m pip install --no-cache-dir numpy==2.5.5 scipy==1.18.1 joblib==1.6.0 scikit-learn==1.9.1 scikit-learn-intelex==2026.2.0 daal==2026.2.0 tbb==2023.2.0 pytest==9.0.2
# loky uses psutil to clean up workers when a CV job fails.
RUN python -m pip install --no-cache-dir psutil==7.2.2
ENV OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

WORKDIR /app
COPY app/ /app/
