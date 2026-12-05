demo:
	pytest -q
	python main.py --help

lint:
	ruff check .

.PHONY: demo lint
