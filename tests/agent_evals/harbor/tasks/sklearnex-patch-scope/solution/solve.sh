#!/bin/sh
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

set -eu
cd /app
cat > notebook.py <<'SOLUTION'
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

from contextlib import contextmanager

from sklearnex import patch_sklearn, sklearn_is_patched, unpatch_sklearn

PATCH = "sklearn.neighbors.KNeighborsClassifier"


@contextmanager
def accelerated_neighbors():
    was_patched = sklearn_is_patched(PATCH)
    if not was_patched:
        patch_sklearn(PATCH, verbose=False)
    try:
        yield
    finally:
        if not was_patched:
            unpatch_sklearn()
SOLUTION
