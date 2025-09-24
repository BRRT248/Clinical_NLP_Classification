
import argparse, numpy as np, pandas as pd
from pathlib import Path

TEMPLATES = {
    "cardio": ["angina", "myocardial", "ischemia", "statin", "ecg", "stemi", "hypertension"],
    "neuro": ["seizure", "stroke", "tremor", "parkinson", "migraine", "aura", "neuron"],
    "resp": ["asthma", "wheeze", "pneumonia", "spo2", "cough", "inhaler", "ventilation"],
    "endo": ["diabetes", "insulin", "hyperglycemia", "hba1c", "metformin", "neuropathy"]
}

def simulate(n=1500, k=4, seed=42):
    rng = np.random.default_rng(seed)
    labels = list(TEMPLATES.keys())[:k]
    rows=[]
    for _ in range(n):
        lab = rng.choice(labels)
        base = rng.choice(TEMPLATES[lab], size=rng.integers(3,6), replace=True)
        noise = rng.choice(sum(TEMPLATES.values(), []), size=rng.integers(1,3), replace=True)
        text = " ".join(list(base)+list(noise))
        rows.append({"text": text, "label": lab})
    return pd.DataFrame(rows)

def main(n, k, out):
    out = Path(out); out.parent.mkdir(parents=True, exist_ok=True)
    df = simulate(n=n, k=k)
    df.to_csv(out, index=False)

if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=1500)
    p.add_argument("--k", type=int, default=4)
    p.add_argument("--out", type=str, default="data/synthetic.csv")
    a=p.parse_args()
    main(a.n,a.k,a.out)
