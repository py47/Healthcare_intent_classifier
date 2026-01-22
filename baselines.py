import argparse
import json

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC

from common_utils import (
    set_seed, load_dataset_from_zip, balanced_sample, make_splits,
    build_label_maps, ensure_dir
)
from metrics_utils import macro_scores, save_confusion_matrix, print_report


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--zip_path", required=True)
    p.add_argument("--csv_name", default="healthcare_intents_120k.csv")
    p.add_argument("--meta_name", default="metadata.json")
    p.add_argument("--per_intent", type=int, default=300)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    set_seed(args.seed)

    df, classes = load_dataset_from_zip(args.zip_path, args.csv_name, args.meta_name)
    df_small = balanced_sample(df, args.per_intent, args.seed)

    train_df, val_df, test_df = make_splits(df_small, args.seed)

    label2id, id2label = build_label_maps(classes)
    for d in (train_df, val_df, test_df):
        d["label_id"] = d["intent"].map(label2id)

    X_train = train_df["text"].tolist()
    y_train = train_df["label_id"].tolist()
    X_test  = test_df["text"].tolist()
    y_test  = test_df["label_id"].tolist()

    vectorizer = TfidfVectorizer(max_df=0.95, min_df=2)
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf  = vectorizer.transform(X_test)

    lr = LogisticRegression(max_iter=1000, random_state=args.seed)
    lr.fit(X_train_tfidf, y_train)
    y_pred_lr = lr.predict(X_test_tfidf)

    svm = LinearSVC(max_iter=10000, random_state=args.seed)
    svm.fit(X_train_tfidf, y_train)
    y_pred_svm = svm.predict(X_test_tfidf)

    ensure_dir("results/metrics")
    ensure_dir("results/figures")
    ensure_dir("artifacts/baselines")

    m_lr = macro_scores(y_test, y_pred_lr, "Logistic Regression")
    m_svm = macro_scores(y_test, y_pred_svm, "Linear SVM")

    save_confusion_matrix(
        y_test, y_pred_lr, classes,
        out_path="results/figures/cm_logreg.png",
        title="Logistic Regression — Confusion Matrix"
    )
    print_report(y_test, y_pred_lr, classes, "Classification report (Logistic Regression):")

    joblib.dump(vectorizer, "artifacts/baselines/tfidf_vectorizer.joblib")
    joblib.dump(lr, "artifacts/baselines/logreg_intents.joblib")
    joblib.dump(svm, "artifacts/baselines/linearsvm_intents.joblib")

    with open("artifacts/label2id.json", "w", encoding="utf-8") as f:
        json.dump(label2id, f, indent=2)
    with open("artifacts/id2label.json", "w", encoding="utf-8") as f:
        json.dump({str(k): v for k, v in id2label.items()}, f, indent=2)

    with open("results/metrics/baselines.json", "w", encoding="utf-8") as f:
        json.dump({"logreg": m_lr, "svm": m_svm}, f, indent=2)

    print("Saved artifacts to: artifacts/ and results/")

if __name__ == "__main__":
    main()
