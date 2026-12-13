PYTHON ?= python
IMAGE  ?= astana-price-estimator
DATA   ?= data/sample/apartments_synthetic.csv

.DEFAULT_GOAL := help
.PHONY: help install data validate train test lint format run docker-build docker-run

help:  ## Show this help
	@grep -E '^[a-z-]+:.*##' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  %-14s %s\n", $$1, $$2}'

install:  ## Install runtime + dev dependencies and the package (editable)
	$(PYTHON) -m pip install -r requirements-dev.txt
	$(PYTHON) -m pip install -e .

data:  ## Generate the SYNTHETIC demo dataset (5000 rows, seed 42)
	$(PYTHON) scripts/generate_synthetic_data.py --rows 5000 --seed 42 --out $(DATA)

validate:  ## Validate a CSV against the schema (DATA=path/to.csv)
	$(PYTHON) -m astana_price.data.validation $(DATA)

train:  ## Train all models and write models/ and reports/
	$(PYTHON) -m astana_price.train --data $(DATA)

test:  ## Run the test suite with coverage
	$(PYTHON) -m pytest

lint:  ## Ruff lint + format check
	ruff check .
	ruff format --check .

format:  ## Auto-fix lint issues and format the code
	ruff check . --fix
	ruff format .

run:  ## Start the API + web UI on http://localhost:8000
	uvicorn astana_price.api.main:app --host 0.0.0.0 --port 8000 --reload

docker-build:  ## Build the Docker image (trains the model inside the build)
	docker build -t $(IMAGE) .

docker-run:  ## Run the Docker image on http://localhost:8000
	docker run --rm -p 8000:8000 $(IMAGE)
