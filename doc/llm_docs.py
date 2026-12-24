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

import posixpath
from urllib.parse import quote

from bs4 import BeautifulSoup
from docutils import nodes
from sphinx import addnodes
from sphinx.application import Sphinx
from sphinx.transforms.post_transforms import SphinxPostTransform
from sphinx_llm.markdown_builder import (
    SphinxLlmMarkdownBuilder,
    SphinxLlmMarkdownTranslator,
)
from sphinx_tabs.tabs import SphinxTabsPanel, SphinxTabsTablist


class NotebookOutputTransform(SphinxPostTransform):
    """Keep nbsphinx's rich results when rendering Markdown."""

    builders = (SphinxLlmMarkdownBuilder.name,)
    default_priority = 49  # Before Sphinx evaluates only directives.

    def run(self, **kwargs: object) -> None:
        """Select the same rich output as the HTML builder.

        Parameters
        ----------
        **kwargs : object
            Transform options supplied by Sphinx.
        """
        for node in list(self.document.findall(addnodes.only)):
            if node["expr"] == "html" and any(
                "nboutput" in child.get("classes", [])
                for child in node.children
                if isinstance(child, nodes.container)
            ):
                node.replace_self(node.children)


class SklearnexMarkdownTranslator(SphinxLlmMarkdownTranslator):
    """Render documentation tabs and notebook outputs in Markdown."""

    visit_CodeAreaNode = SphinxLlmMarkdownTranslator._pass
    visit_FancyOutputNode = SphinxLlmMarkdownTranslator._pass
    visit_AdmonitionNode = SphinxLlmMarkdownTranslator._pass
    visit_PassthroughTextElement = SphinxLlmMarkdownTranslator._pass
    visit_abbreviation = SphinxLlmMarkdownTranslator._pass
    visit_legend = SphinxLlmMarkdownTranslator._pass
    visit_SphinxTabsTablist = SphinxLlmMarkdownTranslator._skip
    visit_toctree = SphinxLlmMarkdownTranslator._skip
    visit_comment = SphinxLlmMarkdownTranslator._skip

    def _fetch_ref_uri(self, node: nodes.reference) -> str:
        """Keep references to the generated search page in HTML."""
        uri = super()._fetch_ref_uri(node)
        if uri == self.builder.link_token("search"):
            directory = posixpath.dirname(self.builder.current_doc_name) or "."
            return posixpath.relpath("search.html", directory)
        return uri

    def visit_caption(self, node: nodes.caption) -> None:
        """Separate figure captions from the preceding block.

        Parameters
        ----------
        node : docutils.nodes.caption
            Caption being entered.
        """
        self.ensure_eol(2)

    def depart_caption(self, node: nodes.caption) -> None:
        """Separate figure captions from the following block.

        Parameters
        ----------
        node : docutils.nodes.caption
            Caption being left.
        """
        self.ensure_eol(2)

    def visit_SphinxTabsPanel(self, node: SphinxTabsPanel) -> None:
        """Render the tab label immediately before its content.

        Parameters
        ----------
        node : sphinx_tabs.tabs.SphinxTabsPanel
            Panel from the HTML doctree with its associated tab ID.
        """
        tablist = node.parent[0]
        if isinstance(tablist, SphinxTabsTablist):
            label = next(tab for tab in tablist if node["aria-labelledby"] in tab["ids"])
            self.ensure_eol(2)
            nodes.strong("", "", *label.deepcopy().children).walkabout(self)
            self.ensure_eol(2)

    def visit_image(self, node: nodes.image) -> None:
        """Point to the asset copied by the HTML builder.

        Parameters
        ----------
        node : docutils.nodes.image
            Source image or notebook plot.
        """
        asset = self.builder.env.images.get(node["uri"])
        if asset is None:
            super().visit_image(node)
            return
        directory = posixpath.dirname(self.builder.current_doc_name) or "."
        image = node.copy()
        image["uri"] = quote(posixpath.relpath(f"_images/{asset[1]}", directory))
        self.ensure_eol(2)
        super().visit_image(image)
        self.ensure_eol(2)

    def visit_raw(self, node: nodes.raw) -> None:
        """Render notebook text and rich outputs.

        Parameters
        ----------
        node : docutils.nodes.raw
            Raw output in one of the notebook's supported formats.
        """
        formats = node.get("format", "").split()
        if "text" in formats:
            contents = node.astext()
            nodes.literal_block(contents, contents, language="text").walkabout(self)
        elif "html" in formats and "rendered_html" in node.parent.get("classes", []):
            contents = BeautifulSoup(node.astext(), "html.parser")
            for element in contents(["style", "script"]):
                element.decompose()
            self.add(f"<div>\n{contents}\n</div>", prefix_eol=2, suffix_eol=2)
        super().visit_raw(node)


def setup(app: Sphinx) -> dict[str, bool]:
    """Register the Markdown translator.

    Parameters
    ----------
    app : sphinx.application.Sphinx
        Application building the documentation.

    Returns
    -------
    dict of str to bool
        Parallel safety flags for the extension.
    """
    app.add_post_transform(NotebookOutputTransform)
    app.set_translator(SphinxLlmMarkdownBuilder.name, SklearnexMarkdownTranslator)
    return {"parallel_read_safe": True, "parallel_write_safe": True}
