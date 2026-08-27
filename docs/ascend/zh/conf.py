# Configuration file for the Sphinx documentation builder.
#
# This is a self-contained Sphinx root for the Chinese Triton-distributed-ascend
# documentation:
#
#     sphinx-build -b html docs/ascend/zh docs/ascend/_build/zh
#
# See https://www.sphinx-doc.org/en/master/usage/configuration.html

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "_shared"))

import langnav

# -- Project information -----------------------------------------------------

project = "Triton-distributed-ascend"
copyright = "2026 Huawei Technologies Co., Ltd."
author = "Triton-distributed-ascend contributors"

# The short X.Y version.
version = ""
# The full version, including alpha/beta/rc tags.
release = ""

# -- General configuration ---------------------------------------------------

master_doc = "index"

extensions = [
    "myst_parser",
    "sphinx.ext.autosectionlabel",
]

# Prefix section labels with the document name to avoid duplicate label
# warnings across pages.
autosectionlabel_prefix_document = True
autosectionlabel_maxdepth = 2

# The suffix(es) of source filenames.
source_suffix = {
    ".rst": "restructuredtext",
    ".md": "markdown",
}

templates_path = ["../_templates"]

language = "zh_CN"

# Drives the sidebar language switcher in ../_templates/layout.html.
html_context = langnav.html_context("zh", __file__)

# Patterns to ignore when looking for source files. `_build` keeps local build
# output from being picked up as input on a rebuild.
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]

pygments_style = "sphinx"

# -- Options for HTML output -------------------------------------------------

html_title = "Triton-distributed-ascend 文档"
html_theme = "sphinx_rtd_theme"
html_static_path = ["_static", "../_static/language-switcher.css"]

html_css_files = ["language-switcher.css"]
