# Configuration file for the Sphinx documentation builder.
# https://www.sphinx-doc.org/en/master/usage/configuration.html

import os

# -- Project information -----------------------------------------------------
project = 'Triton-distributed-ascend'
copyright = '2026, Huawei Technologies Co., Ltd.'
author = 'Triton-distributed-ascend contributors'

# -- I18n: detect language and root doc ---------------------------------------
_readthedocs_lang = os.environ.get('READTHEDOCS_LANGUAGE')

if _readthedocs_lang:
    _build_lang = _readthedocs_lang.strip().lower().replace('_', '-')
else:
    _build_lang = (os.environ.get('LANGUAGE') or 'en').strip().lower().replace('_', '-')

_is_zh = _build_lang in ('zh-cn', 'zh') or _build_lang.startswith('zh-')
language = 'zh_CN' if _is_zh else 'en'

exclude_patterns = ['_build', 'Thumbs.db', '.DS_Store']
if _is_zh:
    exclude_patterns.extend(['en'])
else:
    exclude_patterns.extend(['zh'])

# -- General configuration ---------------------------------------------------

extensions = [
    "myst_parser",
    "sphinx.ext.autosectionlabel",
]

autosectionlabel_prefix_document = True
autosectionlabel_maxdepth = 2

source_suffix = {
    '.rst': 'restructuredtext',
    '.md': 'markdown',
}

pygments_style = "friendly"

# -- Options for HTML output -------------------------------------------------
html_theme = 'furo'
html_static_path = ['_static']
html_title = 'Triton-distributed-ascend 文档' if _is_zh else 'Triton-distributed-ascend documentation'


def setup(app):
    """Register language switcher assets."""
    app.add_js_file('lang-switcher.js')
    app.add_css_file('lang-switcher.css')
    return {'version': '0.1', 'parallel_read_safe': True}
