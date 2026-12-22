import os, json, random
os.environ['HF_HOME'] = r'D:\phishing-email-ai\hf-cache'
os.environ['HUGGINGFACE_HUB_CACHE'] = r'D:\phishing-email-ai\hf-cache'
os.environ['HF_HUB_DISABLE_SYMLINKS_WARNING'] = '1'

from datasets import load_dataset, ClassLabel
from transformers import (AutoTokenizer, AutoModelForSequenceClassification,
                          DataCollatorWithPadding, TrainingArguments, Trainer)
import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

MODEL_NAME = 'distilbert-base-uncased'
OUT_DIR = r'D:\phishing-email-ai\trained-model-demo'
CACHE = r'D:\phishing-email-ai\hf-cache'

print('Loading dataset...')
ds = load_dataset('zefang-liu/phishing-email-dataset', split='train', cache_dir=CACHE)
# columns: Unnamed: 0, Email Text, Email Type
# normalize
def normalize(ex):
    text = ex.get('Email Text')
    label = ex.get('Email Type')
    text = '' if text is None else str(text)
    label_str = str(label).strip().lower()
    y = 1 if ('phish' in label_str) else 0
    return {'text': text, 'label': y}

ds = ds.map(normalize, remove_columns=ds.column_names)
# drop empty
ds = ds.filter(lambda x: len(x['text'].strip()) > 10)
# shuffle and take small subset for CPU demo
ds = ds.shuffle(seed=42)
# keep balanced small subset (demo-sized for CPU)
n = 300
phish = ds.filter(lambda x: x['label'] == 1).select(range(n))
safe = ds.filter(lambda x: x['label'] == 0).select(range(n))
from datasets import concatenate_datasets
small = concatenate_datasets([phish, safe]).shuffle(seed=42)
# split
split = small.train_test_split(test_size=0.2, seed=42)
train_ds = split['train']
eval_ds = split['test']
print('Train:', len(train_ds), 'Eval:', len(eval_ds))

labels = ['Legitimate', 'Phishing']
id2label = {0:'Legitimate', 1:'Phishing'}
label2id = {'Legitimate':0, 'Phishing':1}

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, cache_dir=CACHE)

def tok(batch):
    return tokenizer(batch['text'], truncation=True, max_length=256)

train_tok = train_ds.map(tok, batched=True, remove_columns=['text'])
eval_tok = eval_ds.map(tok, batched=True, remove_columns=['text'])

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME, num_labels=2, id2label=id2label, label2id=label2id, cache_dir=CACHE
)

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    acc = accuracy_score(labels, preds)
    p, r, f1, _ = precision_recall_fscore_support(labels, preds, average='binary')
    return {'accuracy': acc, 'precision': p, 'recall': r, 'f1': f1}

args = TrainingArguments(
    output_dir=r'D:\phishing-email-ai\train-output',
    eval_strategy='epoch',
    save_strategy='epoch',
    learning_rate=2e-5,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=16,
    num_train_epochs=1,
    weight_decay=0.01,
    logging_steps=10,
    load_best_model_at_end=True,
    metric_for_best_model='f1',
    report_to='none',
    fp16=False,
    use_cpu=True,
)

trainer = Trainer(
    model=model,
    args=args,
    train_dataset=train_tok,
    eval_dataset=eval_tok,
    processing_class=tokenizer,
    data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
    compute_metrics=compute_metrics,
)

print('Training...')
train_result = trainer.train()
print('Train result:', train_result.metrics)

print('Evaluating...')
metrics = trainer.evaluate()
print('Eval metrics:', metrics)

trainer.save_model(OUT_DIR)
tokenizer.save_pretrained(OUT_DIR)
with open(os.path.join(OUT_DIR, 'training_metrics.json'), 'w') as f:
    json.dump({'train': train_result.metrics, 'eval': metrics}, f, indent=2)

# quick test
from transformers import pipeline
clf = pipeline('text-classification', model=OUT_DIR, tokenizer=OUT_DIR, truncation=True, max_length=256)
samples = [
    'Subject: Urgent! Your account will be suspended. Click here to verify: http://bit.ly/verify-now',
    'Hi team, attached is the meeting agenda for tomorrow at 10am. Please review.',
    'hqalo saya dari microsoft ingin memberitahu bahwa bayaran anda nunggak 100$',
]
for s in samples:
    print(s[:60], '->', clf(s)[0])
print('SAVED_TO', OUT_DIR)
