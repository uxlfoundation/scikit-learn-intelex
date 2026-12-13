# ==============================================================================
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
# ==============================================================================

import os
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import unquote

from bs4 import BeautifulSoup


class MarkdownExportTest(unittest.TestCase):
    """Test conversion of Sphinx constructs used in the published site."""

    def test_every_built_page_has_markdown(self) -> None:
        """Check the full Sphinx output when the docs build is available."""
        html_dir = os.environ.get("DOCS_HTML_DIR")
        if not html_dir:
            self.skipTest("DOCS_HTML_DIR is required for the full build check")

        root = Path(html_dir)
        html_pages = {page.relative_to(root) for page in root.rglob("*.html")}
        markdown_pages = {page.relative_to(root) for page in root.rglob("*.md")}
        self.assertIn(Path("index.html"), html_pages)
        self.assertSetEqual(
            markdown_pages, {page.with_suffix(".md") for page in html_pages}
        )
        for page in sorted(markdown_pages):
            with self.subTest(page=page):
                self.assertTrue((root / page).read_text(encoding="utf-8").strip())
                html = (root / page.with_suffix(".html")).read_text(encoding="utf-8")
                alternates = BeautifulSoup(html, "html.parser").select(
                    'head link[rel="alternate"][type="text/markdown"]'
                )
                self.assertEqual(len(alternates), 1)
                self.assertEqual(unquote(alternates[0]["href"]), page.name)

    def test_preserves_document_content(self) -> None:
        """Keep tab contents, table cells, anchors, links, and notebook assets."""
        with TemporaryDirectory() as directory:
            root = Path(directory)
            samples = root / "samples"
            samples.mkdir()
            modules = root / "_modules"
            modules.mkdir()
            homepage = """<html><head><title>Quick start</title></head><body>
            <nav>Site navigation</nav><main role="main">
            <section id="quick-start"><h1>Quick start</h1>
            <div role="tablist">
              <button role="tab" aria-controls="pip">From PyPI</button>
              <button role="tab" aria-controls="conda">From conda-forge</button>
            </div>
            <div role="tabpanel" id="pip">pip install package</div>
            <div role="tabpanel" id="conda" hidden>conda install package</div>
            <details><summary>Results</summary>
              <table><tr><th>Method</th><th>Result</th></tr>
              <tr><td>Prediction</td><td><p>395.8x</p><pre>model.predict(X)</pre></td></tr></table>
            </details>
            <a class="reference internal" href="samples/example.html?run=1#example">Example</a>
            <a href="_modules/example.html#predict"><span class="viewcode-link">[source]</span></a>
            </section></main></body></html>"""
            (root / "index.html").write_text(homepage, encoding="utf-8")
            (samples / "example.html").write_text(
                """<html><head><title>Example</title></head><body>
                <main role="main"><h1 id="example">Example</h1>
                <img src="../_images/plot.png" alt="Four separated clusters">
                <div class="highlight-ipython3"><pre><span>print(</span>42)</pre></div>
                <a href="../index.html#quick-start">Quick start</a></main></body></html>""",
                encoding="utf-8",
            )
            (modules / "example.html").write_text(
                """<html><head><title>Example source</title></head><body>
                <main role="main"><pre><div class="viewcode-block" id="predict"><a
                class="viewcode-back" href="../index.html#quick-start">[docs]</a>def predict():
    return 42
</div></pre></main></body></html>""",
                encoding="utf-8",
            )
            subprocess.run(
                [
                    sys.executable,
                    str(Path(__file__).with_name("export_markdown.py")),
                    directory,
                ],
                check=True,
                stdout=subprocess.PIPE,
            )

            for page in (root / "index.md", samples / "example.md"):
                result = subprocess.run(
                    ["pandoc", "--from=gfm", "--to=html", "--no-highlight", str(page)],
                    capture_output=True,
                    check=True,
                    encoding="utf-8",
                )
                document = BeautifulSoup(result.stdout, "html.parser")
                if page.name == "index.md":
                    text = document.get_text(" ", strip=True)
                    self.assertNotIn("Site navigation", text)
                    self.assertIn("From PyPI pip install package", text)
                    self.assertIn("From conda-forge conda install package", text)
                    self.assertIsNotNone(document.select_one('[id="quick-start"]'))
                    self.assertIsNotNone(
                        document.select_one('a[href="samples/example.md?run=1#example"]')
                    )
                    self.assertIsNotNone(
                        document.select_one('a[href="_modules/example.html#predict"]')
                    )
                    self.assertIn(
                        "395.8x model.predict(X)",
                        document.table.get_text(" ", strip=True),
                    )
                else:
                    self.assertIsNotNone(document.select_one('[id="example"]'))
                    self.assertIsNotNone(
                        document.select_one('a[href="../index.md#quick-start"]')
                    )
                    self.assertIsNotNone(
                        document.select_one(
                            'img[src="../_images/plot.png"][alt="Four separated clusters"]'
                        )
                    )
                    self.assertEqual(document.pre.get_text(strip=True), "print(42)")
