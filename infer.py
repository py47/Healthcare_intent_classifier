import argparse
import json
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification


def load_id2label():
    with open("artifacts/id2label.json", "r", encoding="utf-8") as f:
        raw = json.load(f)
    return {int(k): v for k, v in raw.items()}


def predict_topk(model, tokenizer, id2label, text: str, top_k: int):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    model.eval()

    enc = tokenizer([text], padding=True, truncation=True, max_length=128, return_tensors="pt")
    enc = {k: v.to(device) for k, v in enc.items()}

    with torch.no_grad():
        probs = torch.softmax(model(**enc).logits[0], dim=-1).detach().cpu()

    vals, idxs = torch.topk(probs, k=top_k)
    return [(id2label[int(i)], float(v)) for v, i in zip(vals, idxs)]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model_dir", default="artifacts/models/distilbert")
    p.add_argument("--text", required=True)
    p.add_argument("--top_k", type=int, default=3)
    p.add_argument("--oos_threshold", type=float, default=0.0)
    args = p.parse_args()

    id2label = load_id2label()
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(args.model_dir)

    topk = predict_topk(model, tokenizer, id2label, args.text, args.top_k)
    top_label, top_prob = topk[0]

    if args.oos_threshold and top_prob < args.oos_threshold:
        print("Prediction: OOS")
    else:
        print(f"Prediction: {top_label}")

    print("Top-k:")
    for lbl, p_ in topk:
        print(f"  {lbl}: {p_:.4f}")

if __name__ == "__main__":
    main()
