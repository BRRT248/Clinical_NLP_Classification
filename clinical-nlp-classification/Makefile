
PY?=python

simulate:
	$(PY) -m src.data.simulate --n 1500 --k 4 --out data/synthetic.csv

train:
	$(PY) -m src.models.train --data data/synthetic.csv --artifacts artifacts

figures:
	$(PY) -m src.analysis.plots --artifacts artifacts --outdir figures
