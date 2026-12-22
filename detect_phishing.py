import os, json, sys

# simple CLI wrapper
MODEL_ID = 'Auguzcht/securisense-phishing-detection'
CACHE = r'D:\phishing-email-ai\hf-cache'
os.environ['HF_HOME'] = CACHE
os.environ['HUGGINGFACE_HUB_CACHE'] = CACHE
os.environ['HF_HUB_DISABLE_SYMLINKS_WARNING'] = '1'

from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, cache_dir=CACHE, local_files_only=True)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_ID, cache_dir=CACHE, local_files_only=True)
model.eval()

def predict(text: str):
    inputs = tokenizer(text, return_tensors='pt', truncation=True, max_length=512)
    with torch.no_grad():
        logits = model(**inputs).logits
        probs = torch.softmax(logits, dim=-1)[0].tolist()
    labels = model.config.id2label
    scored = sorted([(labels[i], float(probs[i])) for i in range(len(probs))], key=lambda x: x[1], reverse=True)
    top = scored[0]
    return {'label': top[0], 'confidence': round(top[1], 6), 'scores': {l: round(s, 6) for l, s in scored}}

if __name__ == '__main__':
    if len(sys.argv) > 1:
        text = ' '.join(sys.argv[1:])
    else:
        print('Paste email text, then press Ctrl+Z and Enter:')
        text = sys.stdin.read()
    if not text.strip():
        print('No text provided.')
        sys.exit(1)
    result = predict(text)
    print(json.dumps(result, indent=2, ensure_ascii=False))
