# AGENTS.md - Documentation (doc/)

## Purpose
Sphinx-based documentation generation system for Intel Extension for scikit-learn.

## Key Files
- `sources/conf.py`: Sphinx configuration with extensions
- `build-doc.sh`: Documentation build automation
- `sources/algorithms.rst`: Algorithm support matrix
- `sources/daal4py.rst`: API reference with autodoc

## Build System
- **Sphinx Extensions**: autodoc, nbsphinx, intersphinx, napoleon
- **Notebook Integration**: Jupyter notebooks included via nbsphinx
- **Cross-References**: Links to sklearn, numpy, pandas documentation
- **Deployment**: Automated GitHub Pages deployment on releases

## Content Structure
- **User Guides**: Quick start, installation, performance optimization
- **API Reference**: Auto-generated from docstrings
- **Examples**: Real-world applications and Jupyter tutorials
- **Developer Docs**: Distributed computing, contribution guidelines

## Build Commands
Local development: `make html`
Production deployment: `./build-doc.sh --gh-pages`

## Documentation Guidelines
- Use reStructuredText format for documentation files
- Include proper docstrings for autodoc generation
- Test documentation builds locally before submitting
- Maintain cross-references and intersphinx links

## Rules for Changes
- When a fact changes, update every place it appears, including `README.md` (the PyPI description via `setup.py`) and `doc/sources/tests.rst` for test commands.
- Use Sphinx roles for API names (`:obj:`, `:class:`, `:func:`) and the `|sklearnex|` / `|onedal|` substitutions from `rst_prolog` in `sources/conf.py`, not raw double backticks or spelled-out product names.
- Keep pages user-facing. Implementation detail belongs in code comments or `AGENTS.md`.
- When revising a page, shorten or replace text rather than appending to it.
- When adding, renaming, or removing a user-facing page in `sources/`, update its link in `llms.txt`. It is deployed outside Sphinx, so the link checker won't catch a stale entry.
