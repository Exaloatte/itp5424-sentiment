import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, roc_curve, auc

os.makedirs("results", exist_ok=True)
os.makedirs("figures", exist_ok=True)

required_files = [
    "results/classical_metrics.csv",
    "results/classical_predictions.csv",
    "results/distilbert_metrics.csv",
    "results/distilbert_predictions.csv",
]
missing = [f for f in required_files if not os.path.exists(f)]
if missing:
    print("ERROR: Missing required input files from Member B / Member C:")
    for f in missing:
        print(f"  - {f}")
    sys.exit(1)

# 1. Combine metrics into master comparison table
classical_m = pd.read_csv("results/classical_metrics.csv")
distil_m = pd.read_csv("results/distilbert_metrics.csv")

comparison_df = (
    pd.concat([classical_m, distil_m], ignore_index=True)
    .sort_values(by="Macro_F1", ascending=False)
    .reset_index(drop=True)
)
comparison_df.to_csv("results/model_comparison.csv", index=False)
print("================ Master Model Comparison ================")
print(comparison_df.to_string(index=False))

# Identify best classical model by Macro-F1
best_classical = classical_m.sort_values(by="Macro_F1", ascending=False).iloc[0]["Model"]
print(f"\nBest Classical Model (by Macro-F1): {best_classical}")

# 2. Load predictions
c_preds = pd.read_csv("results/classical_predictions.csv")
d_preds = pd.read_csv("results/distilbert_predictions.csv")
y_true = c_preds["y_true"].values

# 3. Plot Confusion Matrices: Best Classical vs. DistilBERT
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
pairs = [
    (best_classical, c_preds[f"{best_classical}_pred"].values),
    ("DistilBERT", d_preds["DistilBERT_pred"].values),
]

for ax, (name, y_pred) in zip(axes, pairs):
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        xticklabels=["Pred Neg (0)", "Pred Pos (1)"],
        yticklabels=["True Neg (0)", "True Pos (1)"],
        ax=ax,
    )
    ax.set_title(f"{name} Confusion Matrix", fontsize=12, fontweight="bold")
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")

plt.tight_layout()
plt.savefig("figures/06_confusion_matrices.png", dpi=200)
plt.close()

# 4. Plot ROC Curves for all 4 models
plt.figure(figsize=(7.5, 6))
score_map = {
    "LogReg": c_preds["LogReg_score"].values,
    "LinearSVC": c_preds["LinearSVC_score"].values,
    "MultinomialNB": c_preds["MultinomialNB_score"].values,
    "DistilBERT": d_preds["DistilBERT_score"].values,
}

for name, y_score in score_map.items():
    fpr, tpr, _ = roc_curve(y_true, y_score)
    roc_auc = auc(fpr, tpr)
    plt.plot(fpr, tpr, lw=2, label=f"{name} (AUC = {roc_auc:.4f})")

plt.plot([0, 1], [0, 1], color="gray", lw=1.2, linestyle="--", label="Random Classifier")
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.02])
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve Comparison (All 4 Models)", fontsize=13, fontweight="bold")
plt.legend(loc="lower right")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("figures/07_roc_curves.png", dpi=200)
plt.close()

# 5. Export 20 misclassified reviews for Error Analysis (balanced FP & FN from DistilBERT)
err_df = pd.DataFrame({
    "raw_text": c_preds["raw_text"],
    "y_true": y_true,
    f"{best_classical}_pred": c_preds[f"{best_classical}_pred"],
    "DistilBERT_pred": d_preds["DistilBERT_pred"],
    "DistilBERT_prob_pos": d_preds["DistilBERT_score"],
})

mistakes = err_df[err_df["y_true"] != err_df["DistilBERT_pred"]].copy()
mistakes["error_type"] = np.where(
    (mistakes["y_true"] == 0) & (mistakes["DistilBERT_pred"] == 1),
    "False Positive (True Neg -> Pred Pos)",
    "False Negative (True Pos -> Pred Neg)",
)

fp = mistakes[mistakes["y_true"] == 0]
fn = mistakes[mistakes["y_true"] == 1]

n_fp = min(10, len(fp))
n_fn = min(10, len(fn))
sample_fp = fp.sample(n=n_fp, random_state=42)
sample_fn = fn.sample(n=n_fn, random_state=42)
error_20 = pd.concat([sample_fp, sample_fn], ignore_index=True)

# Top up to 20 if one error type had fewer than 10 rows
if len(error_20) < 20 and len(mistakes) > len(error_20):
    remaining = mistakes.drop(sample_fp.index.union(sample_fn.index))
    extra = remaining.sample(n=min(20 - len(error_20), len(remaining)), random_state=42)
    error_20 = pd.concat([error_20, extra], ignore_index=True)

error_20["manual_error_category"] = ""
error_20["notes"] = ""
error_20.to_csv("results/error_analysis_20.csv", index=False)

print("\nSaved:")
print("  - results/model_comparison.csv")
print("  - figures/06_confusion_matrices.png")
print("  - figures/07_roc_curves.png")
print("  - results/error_analysis_20.csv")