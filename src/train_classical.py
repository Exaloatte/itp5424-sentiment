import os
import time
import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
    confusion_matrix,
    classification_report,
)

os.makedirs("models", exist_ok=True)
os.makedirs("results", exist_ok=True)

# 1. Load shared stratified train/test split
tr = pd.read_csv("data/train.csv")
te = pd.read_csv("data/test.csv")

X_train = tr["clean_text"].fillna("")
y_train = tr["label"].values
X_test = te["clean_text"].fillna("")
y_test = te["label"].values

# 2. Define 3 classical TF-IDF pipelines (keeps stop words & negations)
def make_pipeline(clf):
    return Pipeline([
        ("tfidf", TfidfVectorizer(
            max_features=50000,
            ngram_range=(1, 2),
            min_df=2,
            sublinear_tf=True,
        )),
        ("clf", clf),
    ])

models = {
    "LogReg": make_pipeline(
        LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)
    ),
    "LinearSVC": make_pipeline(
        LinearSVC(class_weight="balanced", random_state=42)
    ),
    "MultinomialNB": make_pipeline(MultinomialNB()),
}

metrics_rows = []
preds_df = pd.DataFrame({
    "raw_text": te["raw_text"].fillna(""),
    "clean_text": X_test,
    "y_true": y_test,
})

# 3. Train, evaluate, and save outputs
for name, pipe in models.items():
    t0 = time.time()
    pipe.fit(X_train, y_train)
    train_sec = round(time.time() - t0, 2)

    y_pred = pipe.predict(X_test)
    if hasattr(pipe, "predict_proba"):
        y_score = pipe.predict_proba(X_test)[:, 1]
    else:
        y_score = pipe.decision_function(X_test)

    acc = accuracy_score(y_test, y_pred)
    macro_f1 = f1_score(y_test, y_pred, average="macro")
    auc = roc_auc_score(y_test, y_score)
    prec, rec, _, _ = precision_recall_fscore_support(y_test, y_pred, labels=[0, 1])

    print(f"\n================ {name} ({train_sec}s) ================")
    print(f"Accuracy: {acc:.4f} | Macro-F1: {macro_f1:.4f} | ROC-AUC: {auc:.4f}")
    print(classification_report(y_test, y_pred, digits=4, target_names=["Neg (0)", "Pos (1)"]))
    print("Confusion Matrix (rows=true, cols=pred):\n", confusion_matrix(y_test, y_pred))

    joblib.dump(pipe, f"models/{name}.pkl")
    preds_df[f"{name}_pred"] = y_pred
    preds_df[f"{name}_score"] = np.round(y_score, 6)

    metrics_rows.append({
        "Model": name,
        "Accuracy": round(acc, 4),
        "Macro_F1": round(macro_f1, 4),
        "Neg_Precision": round(prec[0], 4),
        "Neg_Recall": round(rec[0], 4),
        "Pos_Precision": round(prec[1], 4),
        "Pos_Recall": round(rec[1], 4),
        "ROC_AUC": round(auc, 4),
        "Train_Time_Sec": train_sec,
    })

# 4. Export metrics and predictions for Member D
pd.DataFrame(metrics_rows).to_csv("results/classical_metrics.csv", index=False)
preds_df.to_csv("results/classical_predictions.csv", index=False)
print("\nSaved models/*.pkl, results/classical_metrics.csv, and results/classical_predictions.csv")