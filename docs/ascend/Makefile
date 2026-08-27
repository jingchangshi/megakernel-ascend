# Minimal Makefile for the Triton-distributed-ascend documentation.
#
# The docs are split per language: `en/` and `zh/` are each a self-contained
# Sphinx root with its own conf.py.
#
#   make -C docs/ascend html          # both languages
#   make -C docs/ascend html-en
#   make -C docs/ascend html-zh
#   make -C docs/ascend clean
#
# HTML lands in _build/<lang>, so a language root can be served directly:
#
#     python3 -m http.server --directory docs/ascend/_build/en
#
# Serving _build itself also works: _root/ is staged there so / redirects to
# /en/, via _redirects on Cloudflare Pages or a meta refresh elsewhere.
#
# linkcheck reports go to _build/linkcheck/<lang> to keep them out of the
# served HTML trees.
#
# Use SPHINXOPTS="-W" to turn warnings into errors, which is what CI should do.

SPHINXOPTS    ?=
SPHINXBUILD   ?= sphinx-build
BUILDDIR      = _build

# Keep the doctree cache out of $(BUILDDIR): the whole of $(BUILDDIR) is
# published as the site, so anything under it ships.
DOCTREES      = .doctrees

.PHONY: help html html-en html-zh root clean linkcheck linkcheck-en linkcheck-zh strict strict-en strict-zh

help:
	@$(SPHINXBUILD) -M help "en" "$(BUILDDIR)/en" $(SPHINXOPTS) $(O)

# root runs from the recipe, not as a prerequisite, so a parallel `make clean
# html` cannot delete $(BUILDDIR) out from under it.
html: html-en html-zh
	@$(MAKE) root

html-en:
	$(SPHINXBUILD) -b html -d "$(DOCTREES)/en" "en" "$(BUILDDIR)/en" $(SPHINXOPTS) $(O)

html-zh:
	$(SPHINXBUILD) -b html -d "$(DOCTREES)/zh" "zh" "$(BUILDDIR)/zh" $(SPHINXOPTS) $(O)

# Redirects / to the English docs. Sphinx never writes to $(BUILDDIR) itself,
# so the site root is staged from _root/.
root:
	mkdir -p "$(BUILDDIR)"
	cp _root/index.html "$(BUILDDIR)/"
	python3 _root/generate_redirects.py
	cp _root/_redirects "$(BUILDDIR)/"

clean:
	rm -rf "$(BUILDDIR)"

linkcheck: linkcheck-en linkcheck-zh

linkcheck-en:
	$(SPHINXBUILD) -b linkcheck -d "$(DOCTREES)/linkcheck-en" "en" "$(BUILDDIR)/linkcheck/en" $(SPHINXOPTS) $(O)

linkcheck-zh:
	$(SPHINXBUILD) -b linkcheck -d "$(DOCTREES)/linkcheck-zh" "zh" "$(BUILDDIR)/linkcheck/zh" $(SPHINXOPTS) $(O)

# Build with warnings as errors. Useful before opening a pull request.
strict: strict-en strict-zh
	@$(MAKE) root

strict-en:
	$(SPHINXBUILD) -b html -W --keep-going -d "$(DOCTREES)/en" "en" "$(BUILDDIR)/en" $(SPHINXOPTS) $(O)

strict-zh:
	$(SPHINXBUILD) -b html -W --keep-going -d "$(DOCTREES)/zh" "zh" "$(BUILDDIR)/zh" $(SPHINXOPTS) $(O)
