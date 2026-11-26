# On Windows without make, run the commands after each target directly.
.PHONY: install test lint run eval benchmark readme

install:
	pip install -r requirements.txt -r requirements-dev.txt

test:
	pytest

lint:
	ruff check .

run:
	python -m src.cli.main

eval:
	python -m scripts.eval_retrieval
	python -m scripts.leakage_eval
	python -m scripts.update_readme_results

benchmark:
	python -m scripts.benchmark_real --model $(MODEL) --runs 20 --prefix-cache-test
	python -m scripts.update_readme_results
