# Build the A&A manuscript.
#
#   make          -- real A&A layout; needs aa.cls and aa.bst from
#                    https://www.aanda.org/for-authors/latex-issues/texnical-background-information
#   make preview  -- rough build with the article class, for checking that the
#                    body compiles when aa.cls is not installed
#   make preview-extended -- the same for the full-length lodestar-extended.tex
#   make clean

TEX  := lodestar.tex
BASE := $(basename $(TEX))

.PHONY: all preview preview-extended clean check-aa

all: check-aa $(BASE).pdf

# SHA-256 of the files in the official A&A macro package v9.4 (March 2026),
# macro-latex-aa.zip from aanda.org. `make` refuses any other aa.cls / aa.bst.
AA_CLS_SHA := 79bc49e070cdb44a246c4536490dff7f4d5c447fa5ee752d6afb4fba4f03587b
AA_BST_SHA := 7be30a1f0cda29f0c150101e52968723bd0e0ad2785213e3e15d08f25203eec9
AA_LNO_SHA := d674156fb82b8a880129201249ebc9b49d316c1b6a8a6e88ac16cbc93827b2e0

check-aa:
	@test -f aa.cls && test "$$(shasum -a 256 aa.cls | cut -d' ' -f1)" = "$(AA_CLS_SHA)" \
	  && test -f aa.bst && test "$$(shasum -a 256 aa.bst | cut -d' ' -f1)" = "$(AA_BST_SHA)" \
	  && test -f linenoaa.sty && test "$$(shasum -a 256 linenoaa.sty | cut -d' ' -f1)" = "$(AA_LNO_SHA)" || { \
	  echo "ERROR: aa.cls / aa.bst / linenoaa.sty missing or not the official v9.4 files."; \
	  echo "  Download the A&A LaTeX package from"; \
	  echo "  https://www.aanda.org/for-authors/latex-issues/texnical-background-information"; \
	  echo "  and put aa.cls, aa.bst and linenoaa.sty in this directory."; \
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

preview-extended:
	@sed -e 's/^\\documentclass{aa}/\\documentclass[a4paper,11pt]{article}\\input{aa-compat}/' \
	     -e 's/^\\bibliographystyle{aa}/\\bibliographystyle{plainnat}/' \
	     $(BASE)-extended.tex > preview-ext.tex
	latexmk -pdf -interaction=nonstopmode preview-ext.tex >/dev/null 2>&1 || true
	@test -f preview-ext.pdf && mv preview-ext.pdf $(BASE)-extended-preview.pdf \
	  && echo "wrote $(BASE)-extended-preview.pdf" \
	  || { echo "extended preview build FAILED; see preview-ext.log"; exit 1; }

clean:
	latexmk -C >/dev/null 2>&1 || true
	rm -f preview.* preview-ext.* $(BASE)-preview.pdf $(BASE)-extended-preview.pdf
