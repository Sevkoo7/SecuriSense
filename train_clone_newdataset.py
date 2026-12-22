import os, json
os.environ['HF_HOME'] = r'D:\phishing-email-ai\hf-cache'
os.environ['HUGGINGFACE_HUB_CACHE'] = r'D:\phishing-email-ai\hf-cache'
os.environ['HF_HUB_DISABLE_SYMLINKS_WARNING'] = '1'

import torch
import torch.nn.functional as F
import numpy as np
from datasets import load_dataset, concatenate_datasets, Dataset
from transformers import (
    AutoTokenizer, AutoModelForSequenceClassification,
    DataCollatorWithPadding, TrainingArguments, Trainer,
)
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

# CLONE of the models currently used by the dashboard (dashboard is untouched)
TEACHER_CLONE = r'D:\phishing-email-ai\clone-dashboard-teacher'
STUDENT_CLONE = r'D:\phishing-email-ai\clone-dashboard-student-v1'
OUT_DIR = r'D:\phishing-email-ai\trained-clone-newdataset'
CACHE = r'D:\phishing-email-ai\hf-cache'
REPORT = r'D:\phishing-email-ai\clone_newdataset_report.json'

# Brand-new dataset, different from zefang-liu and Nazario_5
NEW_DATASET = 'puyang2025/seven-phishing-email-datasets'
N_PER_CLASS = 800

# Hard examples retained as replay so the clone keeps the dashboard's behavior
HARD_LEGIT = [
    "Subject: Invoice INV-1042 for your records\n\nHello,\n\nPlease find the details of invoice INV-1042 for the services provided last month. The payment has been recorded in our system.\n\nIf the amount does not match your records, please reply to this email so we can review it together.\n\nThank you.\nFinance Team",
    "Subject: Receipt for your recent order\n\nHello,\n\nThis email confirms that your order was received and payment was completed. A receipt has been saved to your account. If you need help, simply reply to this message.\n\nThank you.\nCustomer Service",
    "Subject: Team meeting agenda - Friday 10:00 AM\n\nHi team,\n\nPlease find the agenda for tomorrow's meeting at 10:00 AM in Meeting Room B:\n1. Project progress update\n2. Issues from this week\n3. Plan for next week\n\nPlease confirm your attendance. Thank you.\nRina",
    "Subject: Internal system maintenance notice\n\nHello everyone,\n\nThere will be internal system maintenance on Saturday from 10:00 PM to 11:00 PM. During this period, some internal services may be unavailable.\n\nIf you have any questions, please contact the IT team through our official internal channel.\n\nThank you.\nIT Team",
    "Subject: Payroll processing schedule\n\nHello team,\n\nPayroll for this month will be processed on the regular schedule. Please make sure all timesheets are submitted before the deadline.\n\nRegards,\nHR Department",
    "Subject: Your payment receipt is attached\n\nHello,\n\nPlease find attached the receipt for your recent payment. This is for your records and no further action is required.\n\nThank you for your business.\nBilling Team",
    "Subject: Contract renewal reminder\n\nHello,\n\nYour contract renewal documents are ready for review on the official portal at your convenience.\n\nThank you.\nLegal Department",
    "Subject: Office closure for public holiday\n\nHi all,\n\nThe office will be closed on Monday for the public holiday. Normal operations resume on Tuesday. Enjoy the long weekend.\n\nAdministration",
    "Subject: Training session invitation\n\nHello,\n\nYou are invited to an internal training session next week. The agenda and materials are posted on the learning portal. Registration is optional.\n\nThanks,\nLearning Team",
    "Subject: Account statement available\n\nHello,\n\nYour latest account statement is now available in the secure customer portal. Please log in at your convenience to view it.\n\nThank you.\nCustomer Service",
]
HARD_PHISH = [
    "Subject: Urgent: Verify your account to avoid suspension\n\nDear user,\nWe detected unusual sign-in activity. To keep access active, verify your account here:\nhttps://example.invalid/verify-account\n\nIf you do not verify within 24 hours, access may be suspended.\n\nSupport Team (Simulation)",
    "Subject: Action required: Outstanding payment of $100\n\nHello,\nYour payment of $100 is overdue. Please confirm your payment details immediately at:\nhttps://example.invalid/billing\n\nBilling Department (Simulation)",
    "Subject: You have won a prize - claim it now\n\nCongratulations!\nClaim your prize within 2 hours:\nhttps://example.invalid/claim-prize\n\nEnter your personal details to arrange delivery.\n\nCustomer Service (Simulation)",
    "Subject: Password expiration notice - action needed today\n\nDear employee,\nYour network password is scheduled to expire today. To avoid being locked out, update it immediately using the link below:\nhttps://example.invalid/password-reset\n\nThis request is time-sensitive.\n\nIT Helpdesk (Simulation)",
    "Subject: Identity confirmation required\n\nHello,\nWe need you to confirm your identity to continue using our service. Complete the verification here:\nhttps://example.invalid/identity-check\n\nYour account will be limited if this is not completed today.\n\nSupport (Simulation)",
    "Subject: Pending transfer needs your approval\n\nHello,\nA transfer request is waiting for your approval. Review it here:\nhttps://example.invalid/approve-transfer\n\nKindly confirm as soon as possible.\n\nPayments (Simulation)",
    "Subject: Reward card ready for you\n\nHi,\nYou have a reward card waiting. Choose your preferred option and provide your details:\nhttps://example.invalid/reward-card\n\nThis is time limited.\n\nRewards (Simulation)",
    "Subject: Shared document needs your review\n\nHello,\nA colleague shared an important document with you. Please sign in to review it today:\nhttps://example.invalid/view-doc\n\nDocument Service (Simulation)",
    "Subject: Security alert: re-enroll multi-factor authentication\n\nDear user,\nA policy update requires you to re-enroll multi-factor authentication:\nhttps://example.invalid/mfa-enroll\n\nIgnoring this may block your sign-in.\n\nSecurity Administration (Simulation)",
    "Subject: Shipping label payment required\n\nHello,\nYour parcel is on hold because the shipping label fee was not paid. Settle it here:\nhttps://example.invalid/label-fee\n\nCourier (Simulation)",
]

print('Loading NEW dataset:', NEW_DATASET)
ds = load_dataset(NEW_DATASET, split='train', cache_dir=CACHE)
print('Total rows:', len(ds))

def normalize(ex):
    subj = '' if ex.get('subject') is None else str(ex.get('subject')).strip()
    body = '' if ex.get('text') is None else str(ex.get('text')).strip()
    text = (('Subject: ' + subj + '\n\n') if subj else '') + body
    try:
        y = int(str(ex.get('label')).strip())
    except Exception:
        y = 0
    return {'text': text, 'label': 1 if y == 1 else 0}

ds = ds.map(normalize, remove_columns=ds.column_names)
ds = ds.filter(lambda x: len(x['text'].strip()) > 40)
print('After filter:', len(ds))

phish = ds.filter(lambda x: x['label'] == 1).shuffle(seed=21).select(range(N_PER_CLASS))
legit = ds.filter(lambda x: x['label'] == 0).shuffle(seed=21).select(range(N_PER_CLASS))
print('Sampled phishing:', len(phish), 'legitimate:', len(legit))

new_rows = []
for row in list(phish) + list(legit):
    new_rows.append({'text': row['text'], 'label': row['label'], 'distill_weight': 1.0})

hard_rows = []
for t in HARD_LEGIT:
    hard_rows.append({'text': t, 'label': 0, 'distill_weight': 0.5})
for t in HARD_PHISH:
    hard_rows.append({'text': t, 'label': 1, 'distill_weight': 0.5})

all_ds = Dataset.from_list(new_rows + hard_rows).shuffle(seed=21)
split = all_ds.train_test_split(test_size=0.1, seed=21)
train_ds, eval_ds = split['train'], split['test']
print('Train:', len(train_ds), 'Eval:', len(eval_ds))

print('Loading CLONED teacher + CLONED student...')
tokenizer = AutoTokenizer.from_pretrained(STUDENT_CLONE, local_files_only=True)
teacher = AutoModelForSequenceClassification.from_pretrained(TEACHER_CLONE, local_files_only=True)
student = AutoModelForSequenceClassification.from_pretrained(STUDENT_CLONE, local_files_only=True)
teacher.eval()
for p in teacher.parameters():
    p.requires_grad_(False)
for p in student.bert.embeddings.parameters():
    p.requires_grad_(False)
for layer in student.bert.encoder.layer[:6]:
    for p in layer.parameters():
        p.requires_grad_(False)

def tok(batch):
    return tokenizer(batch['text'], truncation=True, max_length=256)

train_tok = train_ds.map(tok, batched=True, remove_columns=['text'])
eval_tok = eval_ds.map(tok, batched=True, remove_columns=['text'])

class DistillTrainer(Trainer):
    def __init__(self, *args, teacher_model=None, alpha=0.5, temperature=2.0, **kwargs):
        super().__init__(*args, **kwargs)
        self.teacher_model = teacher_model
        self.teacher_model.eval()
        for p in self.teacher_model.parameters():
            p.requires_grad_(False)
        self.alpha = alpha
        self.temperature = temperature

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        dw = inputs.pop('distill_weight')
        labels = inputs.pop('labels')
        outputs = model(**inputs)
        logits = outputs.logits
        ce = F.cross_entropy(logits, labels)
        with torch.no_grad():
            t_logits = self.teacher_model(**inputs).logits
        T = self.temperature
        kl = F.kl_div(F.log_softmax(logits / T, dim=-1),
                      F.softmax(t_logits / T, dim=-1), reduction='batchmean') * (T * T)
        loss = ce + self.alpha * dw.mean() * kl
        return (loss, outputs) if return_outputs else loss

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    p, r, f1, _ = precision_recall_fscore_support(labels, preds, average='binary', zero_division=0)
    return {'accuracy': accuracy_score(labels, preds), 'precision': p, 'recall': r, 'f1': f1}

args = TrainingArguments(
    output_dir=r'D:\phishing-email-ai\train-output-clone-newdataset',
    learning_rate=1e-5,
    per_device_train_batch_size=8,
    gradient_accumulation_steps=2,
    per_device_eval_batch_size=16,
    num_train_epochs=1,
    warmup_steps=10,
    weight_decay=0.01,
    logging_steps=15,
    eval_strategy='epoch',
    save_strategy='epoch',
    load_best_model_at_end=True,
    metric_for_best_model='f1',
    remove_unused_columns=False,
    report_to='none',
    fp16=False,
    use_cpu=True,
)

trainer = DistillTrainer(
    model=student, teacher_model=teacher, alpha=0.5, temperature=2.0,
    args=args, train_dataset=train_tok, eval_dataset=eval_tok,
    processing_class=tokenizer,
    data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
    compute_metrics=compute_metrics,
)

print('Training cloned model with NEW dataset...')
train_result = trainer.train()
metrics = trainer.evaluate()
print('Train:', train_result.metrics)
print('Eval:', metrics)

os.makedirs(OUT_DIR, exist_ok=True)
trainer.save_model(OUT_DIR)
tokenizer.save_pretrained(OUT_DIR)
with open(REPORT, 'w', encoding='utf-8') as f:
    json.dump({
        'dataset': NEW_DATASET,
        'n_per_class': N_PER_CLASS,
        'teacher_clone': TEACHER_CLONE,
        'student_clone': STUDENT_CLONE,
        'strategy': ['new 7-source dataset', 'hard replay', 'LwF alpha=0.5',
                     'freeze bottom 6', 'lr=1e-5, 1 epoch'],
        'train_metrics': train_result.metrics,
        'eval_metrics': metrics,
    }, f, indent=2)

print('SAVED_TO', OUT_DIR)
print('REPORT', REPORT)
print('DASHBOARD UNTOUCHED')
