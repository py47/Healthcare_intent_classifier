import json
import numpy as np
import torch
import gradio as gr

from langdetect import detect
from transformers import AutoTokenizer, AutoModelForSequenceClassification, pipeline as hf_pipeline

MODEL_DIR = "artifacts/models/distilbert"

def load_id2label():
    with open("artifacts/id2label.json", "r", encoding="utf-8") as f:
        raw = json.load(f)
    return {int(k): v for k, v in raw.items()}

id2label = load_id2label()
intent_labels = [id2label[i] for i in range(len(id2label))]

tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)

device = "cuda" if torch.cuda.is_available() else "cpu"
model.to(device)
model.eval()

zero_shot = hf_pipeline("zero-shot-classification", model="facebook/bart-large-mnli")
translator_cache = {}

def translate_to_english(text: str) -> str:
    try:
        lang = detect(text)
    except Exception:
        return text
    if lang.lower().startswith("en"):
        return text

    lang_prefix = lang.split("-")[0].lower()
    try:
        if lang_prefix not in translator_cache:
            model_name = f"Helsinki-NLP/opus-mt-{lang_prefix}-en"
            translator_cache[lang_prefix] = hf_pipeline("translation", model=model_name)
        return translator_cache[lang_prefix](text, max_length=256)[0]["translation_text"]
    except Exception:
        return text

def predict_probs(text: str):
    enc = tokenizer(text, return_tensors="pt", truncation=True, padding=True, max_length=128)
    enc = {k: v.to(device) for k, v in enc.items()}
    with torch.no_grad():
        probs = torch.softmax(model(**enc).logits[0], dim=-1).detach().cpu().numpy()
    return probs

def infer(query, multilingual=True, use_oos=True, oos_threshold=0.85, use_zero_shot=True):
    text_en = translate_to_english(query) if multilingual else query

    probs = predict_probs(text_en)
    top_idx = int(np.argmax(probs))
    top_prob = float(probs[top_idx])
    top_label = intent_labels[top_idx]

    is_oos = bool(use_oos) and (top_prob < float(oos_threshold))
    pred_label = "OOS" if is_oos else top_label

    score_dict = {lbl: float(p) for lbl, p in zip(intent_labels, probs)}

    zs = {}
    if use_zero_shot and is_oos:
        zs_out = zero_shot(text_en, candidate_labels=intent_labels + ["Other"])
        zs = {l: float(s) for l, s in zip(zs_out["labels"], zs_out["scores"])}

    return pred_label, score_dict, zs, text_en

demo = gr.Interface(
    fn=infer,
    inputs=[
        gr.Textbox(lines=2, label="User Query"),
        gr.Checkbox(label="Multilingual Support", value=True),
        gr.Checkbox(label="Use OOS (confidence threshold)", value=True),
        gr.Slider(0.0, 1.0, value=0.85, step=0.01, label="OOS threshold"),
        gr.Checkbox(label="Zero-shot suggestions if OOS", value=True),
    ],
    outputs=[
        gr.Textbox(label="Predicted Intent"),
        gr.Label(label="Classifier Confidence Scores"),
        gr.Label(label="Zero-shot Suggestions"),
        gr.Textbox(label="Text used for classification"),
    ],
    title="Healthcare Intent Classifier (Simple Demo)",
    description="Fine-tuned DistilBERT intent classifier with optional translation + OOS + zero-shot fallback."
)

if __name__ == "__main__":
    demo.launch()
