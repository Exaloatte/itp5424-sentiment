import os
import time
import numpy as np
import pandas as pd
import torch
from scipy.special import softmax
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
    confusion_matrix,
    classification_report,
)
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    DataCollatorWithPadding,
    TrainingArguments,
    Trainer,
    set_seed,
)

# 1. Hardware check & reproducibility
print("Using device:", "CUDA GPU" if torch.cuda.is_available() else "CPU (WARNING: slow)")
set_seed(42)
os.makedirs("models/distilbert", exist_ok=True)
os.makedirs("results", exist_ok=True)

# 2. Load data (raw_text preserves punctuation and casing cues for tokenizer)
tr_full = pd.read_csv("data/train.csv")
te = pd.read_csv("data/test.csv")

tr_full["raw_text"] = tr_full["raw_text"].fillna("")
te["raw_text"] = te["raw_text"].fillna("")

# Stratified 90/10 train/validation split
tr_df, val_df = train_test_split(
    tr_full[["raw_text", "label"]],
    test_size=0.1,
    stratify=tr_full["label"],
    random_state=42,
)

# 3. Tokenize (max_length=128)
MODEL_NAME = "distilbert-base-uncased"
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

def tokenize_fn(batch):
    return tokenizer(batch["raw_text"], truncation=True, max_length=128)

train_ds = Dataset.from_pandas(tr_df.reset_index(drop=True)).map(tokenize_fn, batched=True)
val_ds = Dataset.from_pandas(val_df.reset_index(drop=True)).map(tokenize_fn, batched=True)
test_ds = Dataset.from_pandas(te[["raw_text", "label"]].reset_index(drop=True)).map(tokenize_fn, batched=True)

data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

# 4. Evaluation callback
def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {
        "accuracy": accuracy_score(labels, preds),
        "f1": f1_score(labels, preds, average="macro"),
    }

# 5. Initialize model & Trainer (batch_size=16, lr=2e-5, 2 epochs, seed=42)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2)

training_args = TrainingArguments(
    output_dir="out_distilbert",
    num_train_epochs=2,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=32,
    learning_rate=2e-5,
    weight_decay=0.01,
    eval_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    metric_for_best_model="f1",
    greater_is_better=True,
    fp16=torch.cuda.is_available(),
    seed=42,
    report_to="none",
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_ds,
    eval_dataset=val_ds,
    data_collator=data_collator,
    compute_metrics=compute_metrics,
)

# 6. Fine-tune and time it
t0 = time.time()
trainer.train()
train_sec = round(time.time() - t0, 2)
print(f"\nTraining finished in {train_sec}s ({round(train_sec / 60, 2)} min)")

# 7. Evaluate on unseen test.csv
pred_out = trainer.predict(test_ds)
probs = softmax(pred_out.predictions, axis=-1)[:, 1]
y_pred = np.argmax(pred_out.predictions, axis=-1)
y_test = te["label"].values

acc = accuracy_score(y_test, y_pred)
macro_f1 = f1_score(y_test, y_pred, average="macro")
auc = roc_auc_score(y_test, probs)
prec, rec, _, _ = precision_recall_fscore_support(y_test, y_pred, labels=[0, 1])

print("\n================ DistilBERT Test Results ================")
print(f"Accuracy: {acc:.4f} | Macro-F1: {macro_f1:.4f} | ROC-AUC: {auc:.4f}")
print(classification_report(y_test, y_pred, digits=4, target_names=["Neg (0)", "Pos (1)"]))
print("Confusion Matrix (rows=true, cols=pred):\n", confusion_matrix(y_test, y_pred))

# 8. Save metrics & predictions CSVs (push these to GitHub)
pd.DataFrame([{
    "Model": "DistilBERT",
    "Accuracy": round(acc, 4),
    "Macro_F1": round(macro_f1, 4),
    "Neg_Precision": round(prec[0], 4),
    "Neg_Recall": round(rec[0], 4),
    "Pos_Precision": round(prec[1], 4),
    "Pos_Recall": round(rec[1], 4),
    "ROC_AUC": round(auc, 4),
    "Train_Time_Sec": train_sec,
}]).to_csv("results/distilbert_metrics.csv", index=False)

pd.DataFrame({
    "raw_text": te["raw_text"],
    "y_true": y_test,
    "DistilBERT_pred": y_pred,
    "DistilBERT_score": np.round(probs, 6),
}).to_csv("results/distilbert_predictions.csv", index=False)

# 9. Save model + tokenizer locally (zip for Moodle; DO NOT push to GitHub)
model.save_pretrained("models/distilbert")
tokenizer.save_pretrained("models/distilbert")
print("\nSaved results/distilbert_metrics.csv, results/distilbert_predictions.csv, and models/distilbert/")