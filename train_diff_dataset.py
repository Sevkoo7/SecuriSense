import os, json
os.environ['HF_HOME'] = r'D:\phishing-email-ai\hf-cache'
os.environ['HUGGINGFACE_HUB_CACHE'] = r'D:\phishing-email-ai\hf-cache'
os.environ['HF_HUB_DISABLE_SYMLINKS_WARNING'] = '1'

from datasets import load_dataset, concatenate_datasets, Dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification, DataCollatorWithPadding, TrainingArguments, Trainer
import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

MODEL_NAME = 'distilbert-base-uncased'
OUT_DIR = r'D:\phishing-email-ai\trained-model-diff-dataset'
CACHE = r'D:\phishing-email-ai\hf-cache'

print('Loading different dataset: puyang2025/phish-email-datasets (Nazario_5.parquet)...')
ds = load_dataset(
    'puyang2025/phish-email-datasets',
    data_files={'train': ['Nazario_5.parquet']},
    split='train',
    cache_dir=CACHE,
)

def normalize(ex):
    subject = '' if ex.get('subject') is None else str(ex.get('subject'))
    body = '' if ex.get('body') is None else str(ex.get('body'))
    text = (subject + '\n\n' + body).strip()
    return {'text': text, 'label': int(ex.get('label') or 0)}

ds = ds.map(normalize, remove_columns=ds.column_names)
ds = ds.filter(lambda x: len(x['text'].strip()) > 10)

counts = {0: 0, 1: 0}
for y in ds['label']:
    counts[int(y)] = counts.get(int(y), 0) + 1
print('Label counts:', counts)

# Balanced subset; adjust if one class is smaller
n = min(counts.get(0,0), counts.get(1,0), 1200)
legit = ds.filter(lambda x: x['label'] == 0).select(range(n))
phish = ds.filter(lambda x: x['label'] == 1).select(range(n))

# Hard legitimate business emails to reduce false positives on normal admin/business mail
HARD_LEGIT = [
    "Subject: Invoice INV-1042 for your records\n\nHello,\n\nPlease find the details of invoice INV-1042 for the services provided last month. The payment has been recorded in our system.\n\nIf the amount does not match your records, please reply to this email so we can review it together.\n\nThank you.\nFinance Team",
    "Subject: Team meeting agenda - Friday 10:00 AM\n\nHi team,\n\nPlease find the agenda for tomorrow's meeting at 10:00 AM in Meeting Room B:\n1. Project progress update\n2. Issues from this week\n3. Plan for next week\n\nPlease confirm your attendance. Thank you.\nRina",
    "Subject: Internal system maintenance notice\n\nHello everyone,\n\nThere will be internal system maintenance on Saturday from 10:00 PM to 11:00 PM. During this period, some internal services may be unavailable.\n\nIf you have any questions, please contact the IT team through our official internal channel.\n\nThank you.\nIT Team",
    "Subject: Monthly report submission\n\nHi all,\n\nPlease submit your monthly report by Friday using the internal reporting portal. The template and instructions are available on the shared drive.\n\nThank you for your cooperation.\nOperations Team",
    "Subject: Receipt for your recent order\n\nHello,\n\nThis email confirms that we have received your order and payment. A receipt has been attached to your account for your records.\n\nIf you need assistance, reply to this email and our support team will help.\n\nThank you.\nCustomer Service",
]
hard = Dataset.from_dict({'text': HARD_LEGIT, 'label': [0]*len(HARD_LEGIT)})

small = concatenate_datasets([phish, legit, hard]).shuffle(seed=123)
split = small.train_test_split(test_size=0.2, seed=123)
train_ds, eval_ds = split['train'], split['test']
print('Train:', len(train_ds), 'Eval:', len(eval_ds))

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
    output_dir=r'D:\phishing-email-ai\train-output-diff-dataset',
    eval_strategy='epoch',
    save_strategy='epoch',
    learning_rate=3e-5,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=16,
    num_train_epochs=2,
    weight_decay=0.01,
    logging_steps=25,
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

os.makedirs(OUT_DIR, exist_ok=True)
trainer.save_model(OUT_DIR)
tokenizer.save_pretrained(OUT_DIR)
with open(os.path.join(OUT_DIR, 'training_metrics.json'), 'w', encoding='utf-8') as f:
    json.dump({'train': train_result.metrics, 'eval': metrics}, f, indent=2)

from transformers import pipeline
clf = pipeline('text-classification', model=OUT_DIR, tokenizer=OUT_DIR, truncation=True, max_length=256)
tests = {
  'invoice_legit': HARD_LEGIT[0],
  'meeting_legit': HARD_LEGIT[1],
  'maintenance_legit': HARD_LEGIT[2],
  'urgent_phish': 'Subject: Urgent: Verify your account to avoid suspension\n\nDear user,\nWe detected unusual sign-in activity on your account. Verify here: https://example.invalid/verify-account\n\nSupport Team',
}
for name, t in tests.items():
    print(name, '->', clf(t)[0])
print('SAVED_TO', OUT_DIR)
