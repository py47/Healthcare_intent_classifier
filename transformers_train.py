import argparse
import json
import os
import numpy as np

import torch
from datasets import Dataset, DatasetDict
from transformers import (
    AutoTokenizer, AutoModelForSequenceClassification,
    TrainingArguments, Trainer, EarlyStoppingCallback
)

from common_utils import (
    set_seed, load_dataset_from_zip, balanced_sample, make_splits,
    build_label_maps, ensure_dir
)
from metrics_utils import save_confusion_matrix


def compute_metrics(eval_pred):
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=1)
    return {
        "accuracy": accuracy_score(labels, preds),
        "macro_precision": precision_score(labels, preds, average="macro", zero_division=0),
        "macro_recall": recall_score(labels, preds, average="macro", zero_division=0),
        "macro_f1": f1_score(labels, preds, average="macro", zero_division=0),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--zip_path", required=True)
    p.add_argument("--csv_name", default="healthcare_intents_120k.csv")
    p.add_argument("--meta_name", default="metadata.json")
    p.add_argument("--per_intent", type=int, default=300)
    p.add_argument("--seed", type=int, default=42)

    p.add_argument("--model", choices=["distilbert", "bert"], default="distilbert")
    p.add_argument("--max_length", type=int, default=128)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--oos_threshold", type=float, default=0.0)
    args = p.parse_args()

    set_seed(args.seed)

    df, classes = load_dataset_from_zip(args.zip_path, args.csv_name, args.meta_name)
    df_small = balanced_sample(df, args.per_intent, args.seed)
    train_df, val_df, test_df = make_splits(df_small, args.seed)

    label2id, id2label = build_label_maps(classes)
    for d in (train_df, val_df, test_df):
        d["label_id"] = d["intent"].map(label2id)

    train_hf = Dataset.from_pandas(train_df[["text", "label_id"]].rename(columns={"label_id": "label"}))
    val_hf   = Dataset.from_pandas(val_df[["text", "label_id"]].rename(columns={"label_id": "label"}))
    test_hf  = Dataset.from_pandas(test_df[["text", "label_id"]].rename(columns={"label_id": "label"}))
    dataset = DatasetDict(train=train_hf, validation=val_hf, test=test_hf)

    model_name = "distilbert-base-uncased" if args.model == "distilbert" else "bert-base-uncased"
    out_dir = "distilbert-intent" if args.model == "distilbert" else "bert-intent"

    tokenizer = AutoTokenizer.from_pretrained(model_name)

    def tokenize_batch(batch):
        return tokenizer(
            batch["text"],
            padding="max_length",
            truncation=True,
            max_length=args.max_length
        )

    encoded = dataset.map(tokenize_batch, batched=True, remove_columns=["text"])
    encoded = encoded.with_format("torch", columns=["input_ids", "attention_mask", "label"])

    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=len(classes)
    )
    model.config.id2label = id2label
    model.config.label2id = label2id

    use_fp16 = torch.cuda.is_available()

    training_args = TrainingArguments(
        output_dir=out_dir,
        logging_dir="logs",
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        learning_rate=args.lr,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        num_train_epochs=args.epochs,
        weight_decay=0.01,
        warmup_ratio=0.1,
        fp16=use_fp16,
        report_to="none",
        seed=args.seed
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=encoded["train"],
        eval_dataset=encoded["validation"],
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)]
    )

    trainer.train(resume_from_checkpoint=True)

    test_metrics = trainer.evaluate(encoded["test"])
    print("==== Test Metrics ====")
    for k, v in test_metrics.items():
        print(f"{k}: {v:.4f}" if isinstance(v, (float, int)) else f"{k}: {v}")

    preds = trainer.predict(encoded["test"])
    y_pred = np.argmax(preds.predictions, axis=1)

    ensure_dir("results/metrics")
    ensure_dir("results/figures")
    ensure_dir("artifacts/models")

    save_confusion_matrix(
        test_df["label_id"].to_numpy(), y_pred, classes,
        out_path=f"results/figures/cm_{args.model}.png",
        title=f"{args.model.upper()} — Confusion Matrix"
    )

    save_dir = os.path.join("artifacts/models", args.model)
    ensure_dir(save_dir)
    trainer.save_model(save_dir)
    tokenizer.save_pretrained(save_dir)

    with open("artifacts/label2id.json", "w", encoding="utf-8") as f:
        json.dump(label2id, f, indent=2)
    with open("artifacts/id2label.json", "w", encoding="utf-8") as f:
        json.dump({str(k): v for k, v in id2label.items()}, f, indent=2)

    if args.oos_threshold and args.oos_threshold > 0:
        with open("artifacts/oos_threshold.json", "w", encoding="utf-8") as f:
            json.dump({"oos_threshold": float(args.oos_threshold)}, f, indent=2)

    with open(f"results/metrics/{args.model}.json", "w", encoding="utf-8") as f:
        json.dump(test_metrics, f, indent=2)

    print(f"Saved model to: {save_dir}")

if __name__ == "__main__":
    main()
