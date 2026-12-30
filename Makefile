.PHONY: setup test artifacts

setup:
	python3 -m venv .venv
	. .venv/bin/activate && pip install -r requirements.txt

test:
	. .venv/bin/activate && pytest -q

artifacts:
	. .venv/bin/activate && python -m laliga_pipeline.cli --data_dir data --out_dir artifacts

.PHONY: data
# Download/refresh football-data.co.uk season files, validate, and regenerate docs/DATA.md
data:
	. .venv/bin/activate && python -m laliga_pipeline.football_data --data-dir data && python -m laliga_pipeline.validate --data-dir data --report docs/DATA.md > /dev/null

.PHONY: results
# Walk-forward evaluation on the validation window; regenerates docs/RESULTS.md
results:
	. .venv/bin/activate && python -m laliga_pipeline.evaluate --data-dir data
