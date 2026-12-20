PYTHON ?= python3
.PHONY: article refresh check-paper

article:
	mkdir -p build
	tectonic --keep-logs -o build article.tex
	! grep -E 'Overfull \\[hv]box|Missing character:|There were undefined (references|citations)' build/article.log

refresh:
	$(PYTHON) -m scripts.misis

check-paper:
	$(PYTHON) -m unittest discover -s tests -p 'test_misis*.py'
	$(PYTHON) -m scripts.misis --check
