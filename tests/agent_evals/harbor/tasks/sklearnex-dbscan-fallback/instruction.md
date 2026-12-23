<!--
Copyright contributors to the oneDAL project

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
-->

# Diagnose clustering requests that fall back

A clustering service calls sklearnex DBSCAN and lets customers choose
the metric and neighbor search algorithm. Some requests silently run
on the scikit-learn backend. The team needs a small diagnostic in
`incident.py` that reports the checks that blocked acceleration.

Complete `diagnose(X, algorithm, metric)`. Fit with the supplied
arguments and preserve `eps=0.4` and `min_samples=4`. Return a dict
with the NumPy array `labels`, a `backend` of `"onedal"` or
`"scikit-learn"`, and an `unsupported` list with any failed
`"algorithm"` and `"metric"` checks. An accelerated call returns an
empty list. Read the library's actual diagnostic output for the call.

Operators still need the requested clustering and noise assignments
when the backend falls back. The verifier supplies several parameter
combinations and synthetic datasets.
