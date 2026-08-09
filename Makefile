.PHONY: install install-hf test lint demo clean

install:
	python -m pip install -e ".[dev]"

install-hf:
	python -m pip install -e ".[hf,dev]"

test:
	pytest

lint:
	ruff check .

demo:
	personawatch demo --config configs/experiments/smoke.yaml

clean:
	rm -rf outputs .pytest_cache .ruff_cache personawatch.egg-info
