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

3. [Install the Pandoc executable](https://pandoc.org/installing.html) for
   rendering Jupyter notebooks with nbsphinx and verify that it works:

   ```shell
   pandoc --version
   ```

4. Install the documentation dependencies:

   ```shell
   pip install -r requirements-doc.txt
   ```

5. Go to the `doc` folder:

		cd doc

6. Run `./build-doc.sh` to build HTML and Markdown in `_build/html`. To build only HTML, pass argument `--no-md`.

[Sphinx-LLM](https://github.com/NVIDIA/sphinx-llm) publishes Markdown companions
at both `.html.md` and `.md` URLs for each page built from source. The HTML
page's `rel="alternate"` link with type `text/markdown` points to the canonical
`.html.md` URL. Its `rel="describedby"` link points to the nearest `llms.txt`.
Each version has a root `llms.txt` and an `llms-full.txt` for bulk reading.
The [site root index](https://uxlfoundation.github.io/scikit-learn-intelex/llms.txt)
contains curated links to the latest version.
