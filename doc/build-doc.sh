#!/bin/bash
set -e
#===============================================================================
# Copyright 2021 Intel Corporation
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

cd "$(dirname "${BASH_SOURCE[0]}")"
SAMPLES_DIR=sources/samples

# remove the samples folder if it exists
if [ -d "$SAMPLES_DIR" ]; then rm -Rf $SAMPLES_DIR; fi

# create a samples folder
mkdir $SAMPLES_DIR

# copy jupyter notebooks
rsync -a --exclude='daal4py_data_science.ipynb' ../examples/notebooks/*.ipynb "$SAMPLES_DIR"

# build the documentation
export SPHINXOPTS="-W" # used by sphinx-build
export O=${SPHINXOPTS} # makefile overrides SPHINXOPTS

# GitHub Pages publishes the site under its release version.
HTML_DIR=_build/html
if [[ "$*" == *"--gh-pages"* ]]; then
    export DOC_VERSION=$(python -c "from sources.conf import version; print(version)")
    export SPHINXPROJ=scikit-learn-intelex
    export BUILDDIR=_build
    export SOURCEDIR=sources

    HTML_DIR=$BUILDDIR/$SPHINXPROJ/$DOC_VERSION
    sphinx-build -b html $SPHINXOPTS "$SOURCEDIR" "$HTML_DIR"
    echo "<meta http-equiv=\"refresh\" content=\"0; URL='/$SPHINXPROJ/$DOC_VERSION/'\" / >" >> $BUILDDIR/$SPHINXPROJ/index.html
else
    make html
fi

python export_markdown.py "$HTML_DIR"

#Run the link-checker after build avoid rate limit errors
sphinx-build -b linkcheck -j auto $SPHINXOPTS sources _build/linkcheck
