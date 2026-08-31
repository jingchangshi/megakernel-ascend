# Minimal Makefile for the Triton-distributed-ascend documentation.
#
# The docs are split per language: `en/` and `zh/` share the same conf.py
# at the docs root. Language is controlled via LANGUAGE environment variable.
#
#   make -C docs html          # both languages (default)
#   make -C docs html-en
#   make -C docs html-zh
#   make -C docs clean
#
# HTML lands in _build/html/<lang>, deploy from _build/html/:
#
#     python3 -m http.server --directory docs_ascend/_build/html
#
# Files from _root/ are copied to _build/html/ to handle root-level redirects:
# visiting "/" redirects to "/en/". Cloudflare Pages uses the _redirects file;
# other static servers fall back to the meta-refresh in index.html.
#
# linkcheck reports go to _build/linkcheck/<lang> to keep them out of the
# served HTML trees.
#
# Use SPHINXOPTS="-W" to turn warnings into errors, which is what CI should do.

SPHINXOPTS    ?=
SPHINXBUILD   ?= sphinx-build
BUILDDIR      = _build
HTMLDIR       = $(BUILDDIR)/html

# Doctree cache inside $(BUILDDIR)/.doctrees. Only $(HTMLDIR)/ is deployed to
# CDN, so the cache stays local and never ships.
DOCTREES      = $(BUILDDIR)/.doctrees

.PHONY: help html html-en html-zh root clean linkcheck linkcheck-en linkcheck-zh strict strict-en strict-zh

help:
	@$(SPHINXBUILD) -M help "en" "$(HTMLDIR)/en" $(SPHINXOPTS) $(O)

# Default: build both languages
html: html-en html-zh
	@$(MAKE) root

html-en:
	LANGUAGE=en $(SPHINXBUILD) -b html -c . -d "$(DOCTREES)/en" "en" "$(HTMLDIR)/en" $(SPHINXOPTS) $(O)

html-zh:
	LANGUAGE=zh_CN $(SPHINXBUILD) -b html -c . -d "$(DOCTREES)/zh" "zh" "$(HTMLDIR)/zh" $(SPHINXOPTS) $(O)

# Redirects / to the English docs. Sphinx never writes to $(HTMLDIR) itself,
# so the site root is staged from _root/.
root:
	mkdir -p "$(HTMLDIR)"
	cp _root/index.html "$(HTMLDIR)/"
	python3 _root/generate_redirects.py
	cp _root/_redirects "$(HTMLDIR)/"

clean:
	rm -rf "$(BUILDDIR)"

linkcheck: linkcheck-en linkcheck-zh

linkcheck-en:
	LANGUAGE=en $(SPHINXBUILD) -b linkcheck -c . -d "$(DOCTREES)/linkcheck-en" "en" "$(BUILDDIR)/linkcheck/en" $(SPHINXOPTS) $(O)

linkcheck-zh:
	LANGUAGE=zh_CN $(SPHINXBUILD) -b linkcheck -c . -d "$(DOCTREES)/linkcheck-zh" "zh" "$(BUILDDIR)/linkcheck/zh" $(SPHINXOPTS) $(O)

# Build with warnings as errors. Useful before opening a pull request.
strict: strict-en strict-zh
	@$(MAKE) root

strict-en:
	LANGUAGE=en $(SPHINXBUILD) -b html -W --keep-going -c . -d "$(DOCTREES)/en" "en" "$(HTMLDIR)/en" $(SPHINXOPTS) $(O)

strict-zh:
	LANGUAGE=zh_CN $(SPHINXBUILD) -b html -W --keep-going -c . -d "$(DOCTREES)/zh" "zh" "$(HTMLDIR)/zh" $(SPHINXOPTS) $(O)
