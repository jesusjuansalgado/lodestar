# Build the A&A manuscript.
#
#   make          -- real A&A layout; needs aa.cls and aa.bst from
#                    https://www.aanda.org/for-authors/latex-issues/latex-tools
#   make preview  -- rough build with the article class, for checking that the
#                    body compiles when aa.cls is not installed
#   make clean

TEX  := lodestar.tex
BASE := $(basename $(TEX))

.PHONY: all preview clean check-aa

all: check-aa $(BASE).pdf

check-aa:
	@kpsewhich aa.cls > /dev/null 2>&1 || { \
	  echo "ERROR: aa.cls not found."; \
	  echo "  Download the A&A LaTeX package from"; \
	  echo "  https://www.aanda.org/for-authors/latex-issues/latex-tools"; \
	  echo "  and put aa.cls and aa.bst in this directory."; \
	  echo "  Meanwhile, 'make preview' builds the body with the article class."; \
	  exit 1; }

$(BASE).pdf: $(TEX) refs.bib
	latexmk -pdf -interaction=nonstopmode $(TEX)

preview:
	@sed -e 's/^\\documentclass{aa}/\\documentclass[a4paper,11pt]{article}\\input{aa-compat}/' \
	     -e 's/^\\bibliographystyle{aa}/\\bibliographystyle{plainnat}/' \
	     $(TEX) > preview.tex
	latexmk -pdf -interaction=nonstopmode preview.tex >/dev/null 2>&1 || true
	@test -f preview.pdf && mv preview.pdf $(BASE)-preview.pdf \
	  && echo "wrote $(BASE)-preview.pdf" \
	  || { echo "preview build FAILED; see preview.log"; exit 1; }

clean:
	latexmk -C >/dev/null 2>&1 || true
	rm -f preview.* $(BASE)-preview.pdf
