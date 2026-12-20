<!--
Copyright contributors to the oneDAL project
SPDX-License-Identifier: Apache-2.0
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
