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

import argparse
import re
import subprocess
from pathlib import Path
from urllib.parse import quote, unquote, urlsplit

from bs4 import BeautifulSoup, Tag


def prepare_html(page: Path, pages: set[Path], root: Path) -> str:
    """Extract the document and prepare Sphinx markup for Pandoc.

    Parameters
    ----------
    page : pathlib.Path
        HTML page to convert.
    pages : set of pathlib.Path
        HTML pages in the same build.
    root : pathlib.Path
        Root of the Sphinx HTML build.

    Returns
    -------
    str
        HTML fragment containing the document content.
    """
    soup = BeautifulSoup(page.read_text(encoding="utf-8"), "html.parser")
    body = soup.select_one('[role="main"]')
    if body is None:
        raise ValueError(f"{page}: missing Sphinx document body")

    if page == root / "index.html":
        menu = soup.select_one(".wy-menu-vertical")
        if menu is not None:
            contents = soup.new_tag("div")
            heading = soup.new_tag("h2")
            heading.string = "Contents"
            contents.append(heading)
            for group in menu.select(":scope > p.caption, :scope > ul"):
                if group.name == "p":
                    group.name = "h3"
                for sublist in group.select("li > ul"):
                    sublist.decompose()
                contents.append(group)
            body.append(contents)

    for element in body.select(".headerlink, style"):
        element.decompose()
    for label in body.select('[role="tab"][aria-controls]'):
        panel = body.find(id=label["aria-controls"])
        if not isinstance(panel, Tag):
            raise ValueError(f"{page}: missing panel for {label.get_text(strip=True)}")
        title = soup.new_tag("p")
        bold = soup.new_tag("strong")
        bold.string = label.get_text(strip=True)
        title.append(bold)
        panel.insert(0, title)
    for tablist in body.select('[role="tablist"]'):
        tablist.decompose()

    for details in body.select("details"):
        summary = details.find("summary", recursive=False)
        if isinstance(summary, Tag):
            for icon in summary.select("svg"):
                icon.decompose()
            summary.name = "strong"
            summary.wrap(soup.new_tag("p"))
        details.unwrap()
    for figure in body.select("figure, figcaption"):
        figure.name = "div"
    for table in body.select("table"):
        table.attrs.pop("class", None)
    for image in body.select("img"):
        for attribute in ("class", "width", "height", "style"):
            image.attrs.pop(attribute, None)

    for code in body.select("pre"):
        highlight = code.find_parent(class_=re.compile(r"^highlight-"))
        language = "python" if "_modules" in page.relative_to(root).parts else "text"
        if highlight is not None:
            language = next(
                name.removeprefix("highlight-")
                for name in highlight["class"]
                if name.startswith("highlight-")
            )
        code["class"] = {
            "default": "text",
            "none": "text",
            "ipython3": "python",
        }.get(language, language)
        # Sphinx inserts source navigation links inside the preformatted code.
        for source in code.select(".viewcode-block"):
            label = source["id"]
            link = source.select_one(".viewcode-back")
            if link is not None:
                link.string = f"{label} documentation"
                paragraph = soup.new_tag("p", id=source.attrs.pop("id"))
                paragraph.append(link)
                code.insert_before(paragraph)

    # GFM headings regenerate their own IDs. Keep Sphinx's cross-reference targets.
    for element in body.select("[id]"):
        anchor = soup.new_tag("a", id=element.attrs.pop("id"))
        if element.name in {"dt", "p", "span", "h1", "h2", "h3", "h4", "h5", "h6"}:
            element.insert(0, anchor)
        else:
            paragraph = soup.new_tag("p")
            paragraph.append(anchor)
            element.insert_before(paragraph)

    for link in body.select("a[href]"):
        link.attrs.pop("class", None)
        # HTML viewcode anchors are positioned next to the definitions.
        if link.find(class_="viewcode-link") is not None:
            continue
        url = urlsplit(link["href"])
        if url.scheme or url.netloc or not url.path.endswith(".html"):
            continue
        target = (page.parent / unquote(url.path)).resolve()
        if target in pages and target != root / "search.html":
            link["href"] = url._replace(
                path=url.path.removesuffix(".html") + ".md"
            ).geturl()
    return body.decode_contents()


def add_markdown_alternate(page: Path) -> None:
    """Advertise the generated Markdown file in the HTML head.

    Parameters
    ----------
    page : pathlib.Path
        HTML page with a Markdown sibling.
    """
    html = page.read_text(encoding="utf-8")
    href = quote(page.with_suffix(".md").name)
    alternate = f'<link rel="alternate" type="text/markdown" href="{href}">'
    if alternate not in html:
        head, end_head, rest = html.partition("</head>")
        if not end_head:
            raise ValueError(f"{page}: missing Sphinx HTML head")
        page.write_text(f"{head}  {alternate}\n{end_head}{rest}", encoding="utf-8")


def main() -> None:
    """Export Markdown beside the HTML pages of one Sphinx build."""
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("html_dir", type=Path, help="Sphinx HTML output directory")
    root = parser.parse_args().html_dir.resolve()
    pages = {
        page
        for page in root.rglob("*.html")
        if not any(part.startswith(".") for part in page.relative_to(root).parts)
    }
    if root / "index.html" not in pages:
        parser.error(f"{root} does not contain a Sphinx HTML build")

    for page in sorted(pages):
        if page == root / "search.html":
            markdown = "# Search\n\n[Search the documentation](search.html).\n"
        else:
            content = prepare_html(page, pages, root)
            try:
                markdown = subprocess.run(
                    [
                        "pandoc",
                        "--from=html-native_divs-native_spans+tex_math_single_backslash",
                        "--to=gfm",
                        "--wrap=none",
                        "--fail-if-warnings",
                    ],
                    input=content,
                    stdout=subprocess.PIPE,
                    check=True,
                    encoding="utf-8",
                ).stdout
            except subprocess.CalledProcessError as error:
                raise SystemExit(f"Pandoc failed to convert {page}") from error
            if not markdown.strip():
                markdown = f"[View this page as HTML]({page.name}).\n"
        page.with_suffix(".md").write_text(markdown, encoding="utf-8")
        add_markdown_alternate(page)
    print(f"Exported {len(pages)} Markdown pages to {root}")


if __name__ == "__main__":
    main()
