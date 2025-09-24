
import argparse, pandas as pd, numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score, average_precision_score
from sklearn.preprocessing import LabelBinarizer
import joblib

def main(data, artifacts):
    artifacts = Path(artifacts); artifacts.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(data)
    X = df["text"].values
    y = df["label"].values

    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1,2), min_df=2, max_features=20000)),
        ("clf", LogisticRegression(max_iter=2000, class_weight="balanced"))
    ])
    pipe.fit(X_tr, y_tr)
    joblib.dump(pipe, artifacts / "model.joblib")

    y_pred = pipe.predict(X_te)
    y_prob = pipe.predict_proba(X_te)

    lb = LabelBinarizer().fit(y)
    Y_te = lb.transform(y_te)
    auroc = roc_auc_score(Y_te, y_prob, average="macro", multi_class="ovr")
    aupr = average_precision_score(Y_te, y_prob, average="macro")

    with open(artifacts / "metrics.txt","w") as f:
        f.write(classification_report(y_te, y_pred))
        f.write(f"\nMacro AUROC: {auroc:.3f}\nMacro AUCPR: {aupr:.3f}\n")

    oof = pd.DataFrame({"true": y_te, "pred": y_pred})
    for i,cls in enumerate(lb.classes_):
        oof[f"prob_{cls}"] = y_prob[:,i]
    oof.to_csv(artifacts / "holdout_predictions.csv", index=False)

if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--data", type=str, default="data/synthetic.csv")
    p.add_argument("--artifacts", type=str, default="artifacts")
    a=p.parse_args()
    main(a.data, a.artifacts)
