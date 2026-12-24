#!/bin/bash
#===============================================================================
# Copyright 2023 Intel Corporation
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
#===============================================================================

# Args:
# 1 - device name (optional)

ci_dir=$( dirname $( dirname $( realpath "${BASH_SOURCE[0]}" ) ) )
cd "$ci_dir" || exit 1

# selected tests might be set externally
# ('all' - special value to run all tests)
SELECTED_TESTS=${SELECTED_TESTS:-$(python scripts/select_sklearn_tests.py)} || exit $?
if [[ -z "${SELECTED_TESTS//[[:space:]]/}" ]]; then
    echo "No test selection returned. Use SELECTED_TESTS=all for the full suite." >&2
    exit 1
fi
export SELECTED_TESTS

export DESELECT_FLAGS="--public ${DESELECT_FLAGS}"
if [ -n "${SKLEARNEX_PREVIEW}" ]; then
    export DESELECT_FLAGS="--preview ${DESELECT_FLAGS}"
fi
if [ "$1" == "gpu" ]; then
    export DESELECT_FLAGS="--gpu ${DESELECT_FLAGS}"
fi

sklearn_deselection_flags() {
    if [[ ! -f "$1" ]]; then
        echo "Missing exclusion file: $1" >&2
        return 1
    fi
    python ../.circleci/deselect_tests.py "$1" ${DESELECT_FLAGS}
}

DESELECTED_TESTS=$(sklearn_deselection_flags ../deselected_tests.yaml) || exit $?
export DESELECTED_TESTS
if [[ -n "$BASE_DESELECT_FILE" ]]; then
    BASE_DESELECTED_TESTS=$(sklearn_deselection_flags "$BASE_DESELECT_FILE") || exit $?
    export BASE_DESELECTED_TESTS
fi
# manual setting of OCL_ICD_FILENAMES is required in
# specific MSYS environment with conda packages downloaded from intel channel
if [[ "$(uname)" =~ "MSYS" ]] && [ -z "${OCL_ICD_FILENAMES}" ] && [ -n "${CONDA_PREFIX}" ]; then
    export OCL_ICD_FILENAMES=$(find $CONDA_PREFIX -name intelocl64.dll | sed 's/\\/\//g')
fi
if [ -n "${OCL_ICD_FILENAMES}" ]; then
    echo "OCL_ICD_FILENAMES is set to ${OCL_ICD_FILENAMES}"
fi

# Show devices listed by dpctl
if python -c 'import importlib.util, sys; sys.exit(importlib.util.find_spec("dpctl") is None)'; then
    python -c "import dpctl; print(dpctl.get_devices())"
fi

python scripts/run_sklearn_tests.py -d ${1:-none} -c $( dirname $ci_dir )/setup.cfg
exit $?
