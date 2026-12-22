from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch, json, os

MODEL_ID = "Auguzcht/securisense-phishing-detection"
cache = r"D:\phishing-email-ai\hf-cache"
os.makedirs(cache, exist_ok=True)
os.environ["HF_HOME"] = cache
os.environ["HUGGINGFACE_HUB_CACHE"] = cache

print("Downloading/loading:", MODEL_ID)
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, cache_dir=cache)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_ID, cache_dir=cache)
model.eval()

def predict(text):
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=512)
    with torch.no_grad():
        logits = model(**inputs).logits
        probs = torch.softmax(logits, dim=-1)[0].tolist()
    labels = model.config.id2label
    scored = [(labels[i], float(probs[i])) for i in range(len(probs))]
    scored.sort(key=lambda x: x[1], reverse=True)
    return {"label": scored[0][0], "score": round(scored[0][1], 4), "all": [(l, round(s,4)) for l,s in scored]}

samples = [
    "Subject: Urgent! Your account will be suspended. Click here to verify your password: http://bit.ly/verify-now",
    "Hi team, attached is the meeting agenda for tomorrow at 10am. Please review and let me know if you have comments.",
]
for s in samples:
    r = predict(s)
    print(json.dumps({"text": s[:70], **r}, ensure_ascii=False))
print("OK")
