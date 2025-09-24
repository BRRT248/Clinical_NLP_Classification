
# Clinical/Biomedical Text Classification — Baseline + (Optional) Transformers

Advanced NLP pipeline for classifying short clinical notes (synthetic/public) into diagnostic categories.

## Highlights
- Clean train/test split with **stratification**
- **TF-IDF + linear classifier** strong baseline
- Optional **transformer fine-tuning** (if `transformers` + `torch` installed)
- **t-SNE/UMAP**-like 2D projection (via TruncatedSVD) for embeddings
- Robust **evaluation**: confusion matrix, AUROC/AUCPR (one-vs-rest), calibration curve

## Run
```bash
python -m venv .venv && . .venv/bin/activate
pip install -U pip && pip install -r requirements.txt

# simulate data then train + plot
make simulate
make train
make figures
```

## Data
Synthetic dataset (replace later with real/public). `data/synthetic.csv` has `text,label`.

---

**Engineering**: CI workflow, `pyproject.toml`, `pre-commit`, and minimal tests included.
