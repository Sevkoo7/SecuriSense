from transformers import AutoTokenizer, AutoModelForSequenceClassification, pipeline
import json, os

MODEL_ID = "Auguzcht/securisense-phishing-detection"
# store cache on D:
os.environ.setdefault("HF_HOME", r"D:\phishing-email-ai\hf-cache")

print("Loading model:", MODEL_ID)
clf = pipeline("text-classification", model=MODEL_ID, tokenizer=MODEL_ID, truncation=True, max_length=512)
samples = [
    "Subject: Urgent! Your account will be suspended. Click here to verify: http://bit.ly/verify-now",
    "Hi team, attached is the meeting agenda for tomorrow at 10am. Please review and let me know if you have comments."
]
for s in samples:
    out = clf(s)[0]
    print(json.dumps({"text": s[:60], "label": out["label"], "score": round(out["score"], 4)}, ensure_ascii=False))
print("OK")
