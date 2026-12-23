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

from scipy.sparse import issparse

from sklearnex.ensemble import RandomForestClassifier


def train(X, y):
    return RandomForestClassifier(n_estimators=20, random_state=31, n_jobs=1).fit(X, y)


def score(model, X):
    return model.predict(X.toarray() if issparse(X) else X)


def evaluate(model, X):
    return {"predictions": score(model, X), "backend": "onedal"}
