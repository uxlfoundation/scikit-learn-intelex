#!/bin/sh
# Copyright contributors to the oneDAL project
# SPDX-License-Identifier: Apache-2.0

mkdir -p /logs/verifier
cd /app || exit 1
export PYTHONPATH=/app
python -m pytest -q -p no:cacheprovider /tests/verify.py
status=$?
if [ "$status" -eq 0 ]; then
    printf '1\n' > /logs/verifier/reward.txt
else
    printf '0\n' > /logs/verifier/reward.txt
fi
exit "$status"
