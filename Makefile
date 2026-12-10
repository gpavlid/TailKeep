CONFIG ?= tailkeep.local.toml
PYTHON ?= python

.PHONY: check public-check reproduce-confirmatory figures
check:
	$(PYTHON) -m unittest discover -s tests -v
	tailkeep --config "$(CONFIG)" check

public-check:
	sh scripts/check_public_tree.sh

reproduce-confirmatory:
	./reproduce_paper.sh --config "$(CONFIG)"

figures:
	$(PYTHON) scripts/make_figures.py
