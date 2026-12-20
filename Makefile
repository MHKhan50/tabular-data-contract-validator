.PHONY: install test lint format run docker

install:
	python -m pip install "numpy" "pandas" "scikit-learn" "scipy" "pytest>=7"
	python -m pip install -e .

test:
	python -m pytest -q

lint:
	ruff check .
	ruff format --check .

format:
	ruff check --fix .
	ruff format .

run:
	tabcontract --help

docker:
	docker build -t tabular-data-contract-validator .
	docker run --rm tabular-data-contract-validator
