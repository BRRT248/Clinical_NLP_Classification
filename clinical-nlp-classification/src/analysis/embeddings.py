
import argparse, pandas as pd, numpy as np, matplotlib.pyplot as plt
from pathlib import Path
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

def main(data, outdir):
    outdir = Path(outdir); outdir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(data)
    tfidf = TfidfVectorizer(ngram_range=(1,2), min_df=2, max_features=10000)
    X = tfidf.fit_transform(df["text"].values)
    svd = TruncatedSVD(n_components=2, random_state=42)
    Z = svd.fit_transform(X)
    plt.figure()
    for lab in sorted(df["label"].unique()):
        m = df["label"].values == lab
        plt.scatter(Z[m,0], Z[m,1], s=8, label=lab)
    plt.title("2D Projection of TF-IDF Embeddings")
    plt.legend()
    plt.tight_layout()
    plt.savefig(outdir/"embeddings.png")
    plt.close()

if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--data", type=str, default="data/synthetic.csv")
    p.add_argument("--outdir", type=str, default="figures")
    a=p.parse_args()
    main(a.data, a.outdir)
