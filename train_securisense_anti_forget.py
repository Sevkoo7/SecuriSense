import os, json
os.environ['HF_HOME'] = r'D:\phishing-email-ai\hf-cache'
os.environ['HUGGINGFACE_HUB_CACHE'] = r'D:\phishing-email-ai\hf-cache'
os.environ['HF_HUB_DISABLE_SYMLINKS_WARNING'] = '1'

import torch
import torch.nn.functional as F
import numpy as np
from datasets import load_dataset, concatenate_datasets, Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    DataCollatorWithPadding,
    TrainingArguments,
    Trainer,
    pipeline,
)
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

MODEL_NAME = 'Auguzcht/securisense-phishing-detection'
OUT_DIR = r'D:\phishing-email-ai\trained-securisense-finetuned'
CACHE = r'D:\phishing-email-ai\hf-cache'
REPORT = r'D:\phishing-email-ai\securisense_finetune_report.json'

# ---------------------------------------------------------------------------
# Anti-forgetting strategy:
#  1. REHEARSAL/REPLAY    - mix original-domain emails with the new hard cases
#  2. LwF DISTILLATION    - frozen teacher (original SecuriSense) constrains the
#                           student via KL divergence on replay samples
#  3. LAYER FREEZING      - bottom 6 transformer layers are frozen
#  4. LOW LR + 1 EPOCH    - gentle update, best checkpoint chosen on mixed eval
# ---------------------------------------------------------------------------

HARD_LEGIT = [
    "Subject: Invoice INV-1042 for your records\n\nHello,\n\nPlease find the details of invoice INV-1042 for the services provided last month. The payment has been recorded in our system.\n\nIf the amount does not match your records, please reply to this email so we can review it together.\n\nThank you.\nFinance Team",
    "Subject: Invoice INV-2043 for monthly services\n\nHello,\n\nAttached for your records is invoice INV-2043 covering last month's services. The amount has already been paid and no action is required.\n\nPlease contact us if you need a copy of the receipt.\n\nRegards,\nAccounting",
    "Subject: Receipt for your recent order\n\nHello,\n\nThis email confirms that your order was received and payment was completed. A receipt has been saved to your account.\n\nIf you need help, simply reply to this message.\n\nThank you.\nCustomer Service",
    "Subject: Payment confirmation for invoice 7781\n\nHi,\n\nWe confirm that invoice 7781 has been settled in full. Please keep this confirmation for your records.\n\nNo further payment is needed.\n\nThanks,\nAccounts Payable",
    "Subject: Team meeting agenda - Friday 10:00 AM\n\nHi team,\n\nPlease find the agenda for tomorrow's meeting at 10:00 AM in Meeting Room B:\n1. Project progress update\n2. Issues from this week\n3. Plan for next week\n\nPlease confirm your attendance. Thank you.\nRina",
    "Subject: Weekly project status update\n\nHi everyone,\n\nHere is a short update on the project:\n1. The design phase was completed on Monday.\n2. Testing is scheduled for next week.\n3. The final review meeting will be announced later.\n\nPlease update your task tracker by Friday.\n\nBest regards,\nDaniel",
    "Subject: Notes from yesterday's team sync\n\nHello,\n\nSharing the notes from our sync. We agreed on the timeline and owners for each task. Please review them when you have time and send any corrections.\n\nThanks,\nProject Office",
    "Subject: Internal system maintenance notice\n\nHello everyone,\n\nThere will be internal system maintenance on Saturday from 10:00 PM to 11:00 PM. During this period, some internal services may be unavailable.\n\nIf you have any questions, please contact the IT team through our official internal channel.\n\nThank you.\nIT Team",
    "Subject: Scheduled network upgrade\n\nHi all,\n\nThe network team will perform a planned upgrade on Sunday morning. Connectivity may be briefly interrupted. No action is needed from your side.\n\nRegards,\nIT Operations",
    "Subject: Monthly report submission\n\nHi all,\n\nPlease submit your monthly report by Friday using the internal reporting portal. The template and instructions are available on the shared drive.\n\nThank you for your cooperation.\nOperations Team",
    "Subject: Payroll processing schedule\n\nHello team,\n\nThis is a reminder that payroll for this month will be processed on the regular schedule. Please make sure all timesheets are submitted before the deadline.\n\nRegards,\nHR Department",
    "Subject: Contract renewal reminder\n\nHello,\n\nWe are writing to remind you that your contract renewal documents are ready for review. Please log in to the official portal at your convenience to check the details.\n\nThank you.\nLegal Department",
    "Subject: Travel reimbursement approved\n\nHello,\n\nYour travel reimbursement request has been approved. The amount will be included in the next payment cycle.\n\nIf you have questions, please contact the finance office.\n\nThank you.\nFinance Team",
    "Subject: Expense report approved\n\nHi,\n\nYour expense report has been reviewed and approved. You can view the details in the internal expenses system.\n\nNo reply is required.\n\nThanks,\nFinance",
    "Subject: HR policy update\n\nHello everyone,\n\nA minor update to the remote work policy has been published on the internal portal. Please read it when convenient and acknowledge receipt in the system.\n\nThank you.\nHuman Resources",
    "Subject: Benefits enrollment reminder\n\nHello,\n\nThe benefits enrollment window remains open until the end of the month. Details are available on the internal HR portal. This is a routine reminder.\n\nRegards,\nHR",
    "Subject: Performance review schedule\n\nHi,\n\nYour annual performance review has been scheduled. Please check the calendar invite for the time and prepare your self-assessment beforehand.\n\nThank you.\nPeople Team",
    "Subject: Welcome to the team\n\nHello everyone,\n\nPlease join us in welcoming our new colleague who starts next Monday. An introduction session will be held in the afternoon.\n\nBest,\nTeam Lead",
    "Subject: Office closure for public holiday\n\nHi all,\n\nThe office will be closed on Monday for the public holiday. Normal operations resume on Tuesday.\n\nEnjoy the long weekend.\nAdministration",
    "Subject: Training session invitation\n\nHello,\n\nYou are invited to an internal training session next week. The agenda and materials are posted on the learning portal. Registration is optional.\n\nThanks,\nLearning Team",
    "Subject: Quarterly results shared\n\nHi team,\n\nThe quarterly results summary has been shared on the internal drive. Please review it before the next planning meeting.\n\nRegards,\nStrategy Office",
    "Subject: Vendor payment confirmation\n\nHello,\n\nThis confirms that the payment to our vendor for last month has been completed. The remittance advice is available in the finance archive.\n\nThank you.\nProcurement",
    "Subject: Subscription renewal receipt\n\nHello,\n\nYour subscription has been renewed for another term. This receipt is for your records; no payment action is required at this time.\n\nRegards,\nBilling",
    "Subject: Account statement available\n\nHello,\n\nYour latest account statement is now available in the secure customer portal. Please log in at your convenience to view it.\n\nThank you.\nCustomer Service",
]

HARD_PHISH = [
    "Subject: Urgent: Verify your account to avoid suspension\n\nDear user,\nWe detected unusual sign-in activity on your account. To keep your access active, please verify your account here:\nhttps://example.invalid/verify-account\n\nIf you do not verify within 24 hours, your access may be temporarily suspended.\n\nSupport Team (Simulation)",
    "Subject: Action required: Outstanding payment of $100\n\nHello,\nYour payment of $100 is recorded as overdue. Please confirm your payment details immediately at:\nhttps://example.invalid/billing\n\nIgnore this message if you have already paid.\n\nBilling Department (Simulation)",
    "Subject: You have won a prize - claim it now\n\nCongratulations!\nYou have been selected as a winner of our customer reward program. Claim your prize within 2 hours:\nhttps://example.invalid/claim-prize\n\nPlease enter your personal details to arrange delivery.\n\nCustomer Service (Simulation)",
    "Subject: Password expiration notice - action needed today\n\nDear employee,\nYour network password is scheduled to expire today. To avoid being locked out, update it immediately using the link below:\nhttps://example.invalid/password-reset\n\nThis request is time-sensitive.\n\nIT Helpdesk (Simulation)",
    "Subject: Your package could not be delivered\n\nHello,\nWe attempted to deliver your package but failed because the shipping address is incomplete. Please confirm and update your delivery details here:\nhttps://example.invalid/delivery-confirm\n\nThe parcel will be returned if no action is taken within 24 hours.\n\nDelivery Service (Simulation)",
    "Subject: Security alert: re-enroll your multi-factor authentication\n\nDear user,\nA security policy update requires all staff to re-enroll multi-factor authentication. Please scan the QR code or visit the page below before your access is restricted:\nhttps://example.invalid/mfa-enroll\n\nIgnoring this notice may block your sign-in.\n\nSecurity Administration (Simulation)",
    "Subject: Unusual sign-in detected on your account\n\nHello,\nWe noticed a sign-in from an unrecognized device. If this was not you, secure your account immediately:\nhttps://example.invalid/secure-account\n\nPlease act quickly to prevent unauthorized access.\n\nSecurity Team (Simulation)",
    "Subject: Your bank account has been limited\n\nDear customer,\nWe have temporarily limited your account due to incomplete verification. Restore full access by confirming your details:\nhttps://example.invalid/restore-access\n\nFailure to act may result in closure.\n\nBank Support (Simulation)",
    "Subject: Wire transfer confirmation needed\n\nHello,\nA pending wire transfer requires your confirmation. Please review and approve the details at:\nhttps://example.invalid/transfer-confirm\n\nThis must be completed today.\n\nPayments Team (Simulation)",
    "Subject: Gift card reward waiting for you\n\nCongratulations!\nYou have been awarded a gift card. Select your preferred option and provide your details here:\nhttps://example.invalid/gift-card\n\nThis offer is only valid for a limited time.\n\nRewards (Simulation)",
    "Subject: Tax refund pending approval\n\nHello,\nOur records show a tax refund awaiting your confirmation. Please submit your banking details to release it:\nhttps://example.invalid/refund\n\nPlease respond within 24 hours.\n\nTax Office (Simulation)",
    "Subject: Document awaiting your signature\n\nHello,\nA document has been shared with you and needs your electronic signature. Please open it here:\nhttps://example.invalid/sign-document\n\nKindly complete this today.\n\nDocument Service (Simulation)",
    "Subject: Urgent request from your manager\n\nHi,\nI am in a meeting and need you to purchase gift cards for a client. Please handle this quickly and send me the codes.\n\nThanks,\nManager (Simulation)",
    "Subject: Invoice overdue - confirm payment details\n\nHello,\nYour invoice is now overdue. To avoid penalties, please confirm your payment information immediately:\nhttps://example.invalid/invoice-pay\n\nThank you for your prompt action.\n\nBilling (Simulation)",
    "Subject: Security alert - click to review activity\n\nDear user,\nA new security event requires your attention. Review the activity by signing in here:\nhttps://example.invalid/review-activity\n\nPlease do this as soon as possible.\n\nSecurity (Simulation)",
    "Subject: Shipping label payment required\n\nHello,\nYour parcel is on hold because the shipping label fee was not paid. Please settle it here:\nhttps://example.invalid/label-fee\n\nThe package will be returned otherwise.\n\nCourier (Simulation)",
]

print('Loading replay dataset (original domain emails)...')
ds = load_dataset('zefang-liu/phishing-email-dataset', split='train', cache_dir=CACHE)

def normalize(ex):
    text = ex.get('Email Text')
    label_str = str(ex.get('Email Type')).strip().lower()
    return {'text': '' if text is None else str(text),
            'label': 1 if 'phish' in label_str else 0}

ds = ds.map(normalize, remove_columns=ds.column_names)
ds = ds.filter(lambda x: len(x['text'].strip()) > 10)
phish = ds.filter(lambda x: x['label'] == 1).shuffle(seed=7).select(range(600))
safe = ds.filter(lambda x: x['label'] == 0).shuffle(seed=7).select(range(600))

# Replay samples: teacher is trustworthy here -> distillation weight 1.0
replay = []
for row in phish:
    replay.append({'text': row['text'], 'label': row['label'], 'distill_weight': 1.0})
for row in safe:
    replay.append({'text': row['text'], 'label': row['label'], 'distill_weight': 1.0})

# Hard samples: teacher is often wrong here -> let CE dominate (small distill weight)
hard = []
for t in HARD_LEGIT:
    hard.append({'text': t, 'label': 0, 'distill_weight': 0.1})
for t in HARD_PHISH:
    hard.append({'text': t, 'label': 1, 'distill_weight': 0.1})

all_rows = replay + hard
full = Dataset.from_list(all_rows).shuffle(seed=42)
split = full.train_test_split(test_size=0.1, seed=42)
train_ds, eval_ds = split['train'], split['test']
print('Train:', len(train_ds), 'Eval:', len(eval_ds))

print('Loading SecuriSense as BOTH frozen teacher and trainable student...')
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, cache_dir=CACHE)
teacher = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, cache_dir=CACHE)
student = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, cache_dir=CACHE)
teacher.eval()
for p in teacher.parameters():
    p.requires_grad_(False)

# Freeze bottom 6 BERT layers (anti-forgetting + less CPU work)
n_frozen = 0
for p in student.bert.embeddings.parameters():
    p.requires_grad_(False)
    n_frozen += p.numel()
for layer in student.bert.encoder.layer[:6]:
    for p in layer.parameters():
        p.requires_grad_(False)
        n_frozen += p.numel()
total = sum(p.numel() for p in student.parameters())
print('Frozen params:', n_frozen, '/', total, '(%.1f%%)' % (100.0 * n_frozen / total))

def tok(batch):
    return tokenizer(batch['text'], truncation=True, max_length=256)

train_tok = train_ds.map(tok, batched=True, remove_columns=['text'])
eval_tok = eval_ds.map(tok, batched=True, remove_columns=['text'])

class DistillTrainer(Trainer):
    def __init__(self, *args, teacher_model=None, alpha=0.5, temperature=2.0, **kwargs):
        super().__init__(*args, **kwargs)
        self.teacher_model = teacher_model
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
        kl = F.kl_div(
            F.log_softmax(logits / T, dim=-1),
            F.softmax(t_logits / T, dim=-1),
            reduction='batchmean',
        ) * (T * T)
        loss = ce + self.alpha * dw.mean() * kl
        return (loss, outputs) if return_outputs else loss

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    p, r, f1, _ = precision_recall_fscore_support(labels, preds, average='binary', zero_division=0)
    return {'accuracy': accuracy_score(labels, preds), 'precision': p, 'recall': r, 'f1': f1}

args = TrainingArguments(
    output_dir=r'D:\phishing-email-ai\train-output-securisense',
    learning_rate=1e-5,
    per_device_train_batch_size=8,
    gradient_accumulation_steps=2,
    per_device_eval_batch_size=16,
    num_train_epochs=1,
    warmup_steps=10,
    weight_decay=0.01,
    logging_steps=10,
    eval_strategy='epoch',
    save_strategy='epoch',
    load_best_model_at_end=True,
    metric_for_best_model='f1',
    remove_unused_columns=False,   # keep distill_weight!
    report_to='none',
    fp16=False,
    use_cpu=True,
)

trainer = DistillTrainer(
    model=student,
    teacher_model=teacher,
    alpha=0.5,
    temperature=2.0,
    args=args,
    train_dataset=train_tok,
    eval_dataset=eval_tok,
    processing_class=tokenizer,
    data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
    compute_metrics=compute_metrics,
)

print('Training (replay + LwF distillation + frozen lower layers)...')
train_result = trainer.train()
metrics = trainer.evaluate()
print('Train:', train_result.metrics)
print('Eval:', metrics)

os.makedirs(OUT_DIR, exist_ok=True)
trainer.save_model(OUT_DIR)
tokenizer.save_pretrained(OUT_DIR)

# ---- Compare teacher vs student on hard test set and on replay holdout ----
student_clf = pipeline('text-classification', model=OUT_DIR, tokenizer=OUT_DIR,
                       truncation=True, max_length=256, device=-1)
teacher_clf = pipeline('text-classification', model=MODEL_NAME, tokenizer=MODEL_NAME,
                       cache_dir=CACHE, truncation=True, max_length=256, device=-1)

checks = {
    'invoice_legit': HARD_LEGIT[0],
    'meeting_legit': HARD_LEGIT[4],
    'maintenance_legit': HARD_LEGIT[7],
    'payroll_legit': HARD_LEGIT[10],
    'phish_verify': HARD_PHISH[0],
    'phish_payment': HARD_PHISH[1],
    'phish_prize': HARD_PHISH[2],
    'phish_password': HARD_PHISH[3],
    'replay_legit': safe[200]['text'][:800],
    'replay_phish': phish[200]['text'][:800],
}
results = {}
for name, text in checks.items():
    s = student_clf(text)[0]
    t = teacher_clf(text)[0]
    results[name] = {
        'teacher': {'label': t['label'], 'score': round(float(t['score']), 4)},
        'student': {'label': s['label'], 'score': round(float(s['score']), 4)},
    }
    print(name, '| teacher:', t['label'], round(float(t['score']), 4),
          '| student:', s['label'], round(float(s['score']), 4))

with open(REPORT, 'w', encoding='utf-8') as f:
    json.dump({
        'strategy': ['replay', 'LwF distillation (alpha=0.5, T=2)',
                     'freeze bottom 6 layers', 'lr=1e-5, 1 epoch',
                     'best checkpoint on mixed eval'],
        'train_metrics': train_result.metrics,
        'eval_metrics': metrics,
        'comparison': results,
    }, f, indent=2, ensure_ascii=False)

print('SAVED_TO', OUT_DIR)
print('REPORT', REPORT)
