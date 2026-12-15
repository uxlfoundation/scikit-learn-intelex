<!-- file: README.md
******************************************************************************
* Copyright 2024 Intel Corporation
*
* Licensed under the Apache License, Version 2.0 (the "License");
* you may not use this file except in compliance with the License.
* You may obtain a copy of the License at
*
*     http://www.apache.org/licenses/LICENSE-2.0
*
* Unless required by applicable law or agreed to in writing, software
* distributed under the License is distributed on an "AS IS" BASIS,
* WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
* See the License for the specific language governing permissions and
* limitations under the License.
*******************************************************************************/-->

# Build Documentation

Our documentation is written in restructured text markup and built with [Sphinx](http://www.sphinx-doc.org/en/master/).

## Generate Documentation

To build Extension for scikit-Learn documentation locally:

1. Clone the repository:

		git clone https://github.com/uxlfoundation/scikit-learn-intelex.git
		cd scikit-learn-intelex

2. Install the `scikit-learn-intelex` package.

3. [Install the Pandoc executable](https://pandoc.org/installing.html) and
   verify that `pandoc --version` works. Install the Python dependencies from
   the repository root.

		pip install -r requirements-doc.txt

4. Go to the `doc` folder:

		cd doc

5. Run `./build-doc.sh` to build HTML and Markdown in `_build/html`.

The release workflow publishes a `.md` file alongside each `.html` page.
Find it via the HTML page's `rel="alternate"` link with type `text/markdown`
or replace `.html` with `.md` in the page URL. Start at
[`latest/index.md`](https://uxlfoundation.github.io/scikit-learn-intelex/latest/index.md)
for the documentation contents. Markdown links use the same relative paths
for images as the HTML site, so keep the asset folders with a local copy.
The Markdown search page links to the browser search.
If a legacy tag fails Markdown conversion, its HTML release can still proceed.
