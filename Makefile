.PHONY: install data run test
install:
	pip install -r requirements.txt
data:
	python3 src/generate_data.py
run: data
	python3 src/bayesian.py
test:
	pytest -q
