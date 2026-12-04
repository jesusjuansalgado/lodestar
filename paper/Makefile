# Build the manuscript.
#
#   make          -- lodestar.pdf, the short paper for The Open Journal of
#                    Astrophysics, with openjournal.cls (in this directory;
#                    it needs REVTeX 4.1 and epsf, both in TeX Live)
#   make arxiv    -- lodestar-arxiv.tar.gz: the arXiv source of lodestar.pdf
#                    (class file, figures, compiled .bbl), built and checked
#   make preview-extended -- the full-length lodestar-extended.tex, written for
#                    A&A, built with the article class (aa.cls is not
#                    redistributable)
#   make clean

TEX  := lodestar.tex
BASE := $(basename $(TEX))
FIGS  = $(shell sed -n 's/.*\\includegraphics[^{]*{\([^}]*\)}.*/\1/p' $(TEX))

.PHONY: all preview-extended arxiv clean

all: $(BASE).pdf

$(BASE).pdf: $(TEX) numbers.tex refs.bib openjournal.cls
	latexmk -pdf -interaction=nonstopmode $(TEX)

preview-extended:
	@sed -e 's/^\\documentclass{aa}/\\documentclass[a4paper,11pt]{article}\\input{aa-compat}/' \
	     -e 's/^\\bibliographystyle{aa}/\\bibliographystyle{plainnat}/' \
	     $(BASE)-extended.tex > preview-ext.tex
	latexmk -pdf -interaction=nonstopmode preview-ext.tex >/dev/null 2>&1 || true
	@test -f preview-ext.pdf && mv preview-ext.pdf $(BASE)-extended-preview.pdf \
	  && echo "wrote $(BASE)-extended-preview.pdf" \
	  || { echo "extended preview build FAILED; see preview-ext.log"; exit 1; }

# arXiv does not run BibTeX, so the .bbl goes in. The package is compiled in
# arxiv/ before it is packed, and the target fails if anything is undefined.
arxiv:
	@mkdir -p arxiv && find arxiv -mindepth 1 -delete
	@sed -e '/^%%/d' -e 's/^\\graphicspath{{..\/figures\/}}/\\graphicspath{{.\/}}/' \
	     $(TEX) > arxiv/$(BASE).tex
	@cp openjournal.cls numbers.tex refs.bib arxiv/
	@for f in $(FIGS); do cp ../figures/$$f.pdf arxiv/; done
	@cd arxiv && pdflatex -interaction=nonstopmode $(BASE) >/dev/null; bibtex $(BASE) >/dev/null; \
	  pdflatex -interaction=nonstopmode $(BASE) >/dev/null; pdflatex -interaction=nonstopmode $(BASE) >/dev/null; true
	@if grep -E 'undefined|^!' arxiv/$(BASE).log | grep -v 'Font shape'; then \
	  echo "arXiv build has errors; see arxiv/$(BASE).log"; exit 1; fi
	@cd arxiv && tar -czf ../$(BASE)-arxiv.tar.gz $(BASE).tex $(BASE).bbl openjournal.cls numbers.tex \
	  $(addsuffix .pdf,$(FIGS))
	@echo "wrote $(BASE)-arxiv.tar.gz ($$(pdfinfo arxiv/$(BASE).pdf | awk '/Pages/{print $$2}') pages)"

clean:
	latexmk -C >/dev/null 2>&1 || true
	find arxiv -delete 2>/dev/null || true
	rm -f preview-ext.* $(BASE)-extended-preview.pdf $(BASE)-arxiv.tar.gz
