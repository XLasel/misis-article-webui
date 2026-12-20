PYTHON ?= python3
SOFFICE ?= soffice
.PHONY: article journal journal-pdf refresh check-paper

article:
	mkdir -p build
	tectonic --keep-logs -o build article.tex
	! grep -E 'Overfull \\[hv]box|Missing character:|There were undefined (references|citations)' build/article.log

journal:
	$(PYTHON) -m scripts.misis_journal

journal-pdf: journal
	$(SOFFICE) -env:UserInstallation="$$($(PYTHON) -c 'from pathlib import Path; print(Path("build/office-profile").resolve().as_uri())')" --headless --convert-to pdf --outdir build/journal build/journal/article.docx
	test -s build/journal/article.pdf

refresh:
	$(PYTHON) -m scripts.misis

check-paper:
	$(PYTHON) -m unittest discover -s tests -p 'test_misis*.py'
	$(PYTHON) -m scripts.misis --check
