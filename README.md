
# Healthcare Intent Classifier

An end-to-end machine learning project for classifying healthcare-related user queries into predefined intents.  
Built using classical ML baselines and transformer fine-tuning, with an interactive demo for testing.

## Features
- **Classical ML baselines**
  - TF-IDF + Logistic Regression
  - TF-IDF + Linear SVM
- **Transformer models**
  - DistilBERT fine-tuning (primary)
  - Optional BERT-base fine-tuning
- **Evaluation**
  - Accuracy, macro Precision / Recall / F1
  - Confusion matrix visualization
- **Inference**
  - Top-K intent prediction with confidence scores
- **Demo**
  - Gradio web app for interactive testing

---

## Dataset
The dataset is **not included** in this repository.

Expected dataset zip format:
- `healthcare_intents_120k.csv`  
  - columns: `text`, `intent`
- `metadata.json`  
  - key: `intents` (list of intent labels)

Example intents:
```

BOOK_APPOINTMENT, CANCEL_APPOINTMENT, TEST_RESULTS, INSURANCE_QUERY, ...

````

---

## Setup
Create and activate a virtual environment, then install dependencies.

```bash
python -m venv venv
source venv/bin/activate   # Mac / Linux
# venv\Scripts\activate    # Windows

pip install -r requirements.txt
````

---

## Train Classical ML Baselines

Trains TF-IDF + Logistic Regression and Linear SVM.

```bash
python baselines.py --zip_path <DATASET_ZIP> --per_intent 300
```

Outputs:

* baseline models → `artifacts/baselines/`
* metrics → `results/metrics/`
* confusion matrix → `results/figures/`

---

## Train DistilBERT (Recommended)

Fine-tunes DistilBERT on the intent dataset.

```bash
python transformers_train.py \
  --zip_path <DATASET_ZIP> \
  --per_intent 300 \
  --model distilbert \
  --epochs 2
```

Saved model:

```
artifacts/models/distilbert/
```

---

## Train BERT-base (Optional)

Slower but included for comparison.

```bash
python transformers_train.py \
  --zip_path <DATASET_ZIP> \
  --per_intent 300 \
  --model bert \
  --epochs 2
```

---

## Inference (Command Line)

Run inference on a trained model.

```bash
python infer.py \
  --text "I want to cancel my appointment for tomorrow" \
  --top_k 3
```

Example output:

```
Prediction: CANCEL_APPOINTMENT
Top-k:
  CANCEL_APPOINTMENT: 0.98
  RESCHEDULE_APPOINTMENT: 0.01
  TEST_RESULTS: 0.00
```

---

## Gradio Demo

Launch an interactive demo in the browser.

```bash
python app.py
```

Features:

* Live intent prediction
* Confidence scores
* Optional multilingual input
* Optional out-of-scope handling

---

## Project Structure

```
.
|-- baselines.py              # Classical ML models
|--transformers_train.py     # DistilBERT / BERT training
|-- infer.py                  # Inference script
|-- app.py                    # Gradio demo
|-- common_utils.py           # Data loading & helpers
|-- metrics_utils.py          # Metrics & plots
|-- requirements.txt
|-- README.md
```

---

## Notes

* The dataset and trained artifacts are intentionally **excluded** from version control.
* This project focuses on clarity, reproducibility, and explainability rather than heavy framework abstraction.
