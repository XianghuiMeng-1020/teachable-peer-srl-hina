PYTHON ?= python

.PHONY: install test lint ingest coding analysis all verify
install:
	$(PYTHON) -m pip install -r requirements.txt

test:
	$(PYTHON) -m pytest -q

lint:
	$(PYTHON) -m ruff check srlhina tests

ingest:
	$(PYTHON) -m srlhina.pipeline ingest

coding:
	$(PYTHON) -m srlhina.pipeline coding

analysis:
	$(PYTHON) -m srlhina.pipeline analysis

all:
	$(PYTHON) -m srlhina.pipeline all

verify:
	$(PYTHON) -m srlhina.verify
