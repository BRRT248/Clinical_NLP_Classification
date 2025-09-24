
import argparse, pandas as pd, numpy as np, matplotlib.pyplot as plt
from pathlib import Path
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix

def main(artifacts, outdir):
    outdir = Path(outdir); outdir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(Path(artifacts)/"holdout_predictions.csv")
    y_true = df["true"].values
    y_pred = df["pred"].values
    labels = sorted(set(y_true) | set(y_pred))
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    plt.figure()
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)
    disp.plot(values_format="d")
    plt.title("Confusion Matrix (Holdout)")
    plt.tight_layout()
    plt.savefig(outdir/"confusion_matrix.png")
    plt.close()

    prob_cols = [c for c in df.columns if c.startswith("prob_")]
    max_prob = df[prob_cols].max(axis=1)
    correct = (y_true == y_pred).astype(int)
    bins = np.linspace(0,1,11)
    inds = np.digitize(max_prob, bins) - 1
    cal = []
    for i in range(len(bins)-1):
        mask = inds==i
        if mask.sum() == 0:
            cal.append(( (bins[i]+bins[i+1])/2, np.nan))
        else:
            cal.append(( (bins[i]+bins[i+1])/2, correct[mask].mean()))
    xs, ys = zip(*cal)
    plt.figure()
    plt.plot(xs, ys, marker="o", label="Observed accuracy")
    plt.plot([0,1],[0,1], linestyle="--", label="Perfect calibration")
    plt.xlabel("Predicted confidence")
    plt.ylabel("Observed accuracy")
    plt.title("Reliability Plot")
    plt.legend()
    plt.tight_layout()
    plt.savefig(outdir/"reliability.png")
    plt.close()

if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--artifacts", type=str, default="artifacts")
    p.add_argument("--outdir", type=str, default="figures")
    a=p.parse_args()
    main(a.artifacts, a.outdir)
