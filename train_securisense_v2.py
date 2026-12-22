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

MODEL_NAME = 'Auguzcht/securisense-phishing-detection'
OUT_DIR = r'D:\phishing-email-ai\trained-securisense-v2'
CACHE = r'D:\phishing-email-ai\hf-cache'
REPORT = r'D:\phishing-email-ai\securisense_v2_report.json'

HARD_LEGIT = [
    "Subject: Invoice INV-1042 for your records\n\nHello,\n\nPlease find the details of invoice INV-1042 for the services provided last month. The payment has been recorded in our system.\n\nIf the amount does not match your records, please reply to this email so we can review it together.\n\nThank you.\nFinance Team",
    "Subject: Invoice INV-2043 for monthly services\n\nHello,\n\nAttached for your records is invoice INV-2043 covering last month's services. The amount has already been paid and no action is required.\n\nPlease contact us if you need a copy of the receipt.\n\nRegards,\nAccounting",
    "Subject: Receipt for your recent order\n\nHello,\n\nThis email confirms that your order was received and payment was completed. A receipt has been saved to your account. If you need help, simply reply to this message.\n\nThank you.\nCustomer Service",
    "Subject: Payment confirmation for invoice 7781\n\nHi,\n\nWe confirm that invoice 7781 has been settled in full. Please keep this confirmation for your records. No further payment is needed.\n\nThanks,\nAccounts Payable",
    "Subject: Team meeting agenda - Friday 10:00 AM\n\nHi team,\n\nPlease find the agenda for tomorrow's meeting at 10:00 AM in Meeting Room B:\n1. Project progress update\n2. Issues from this week\n3. Plan for next week\n\nPlease confirm your attendance. Thank you.\nRina",
    "Subject: Weekly project status update\n\nHi everyone,\n\nHere is a short update on the project. Please update your task tracker by Friday. Let me know if you have any questions.\n\nBest regards,\nDaniel",
    "Subject: Internal system maintenance notice\n\nHello everyone,\n\nThere will be internal system maintenance on Saturday from 10:00 PM to 11:00 PM. During this period, some internal services may be unavailable.\n\nIf you have any questions, please contact the IT team through our official internal channel.\n\nThank you.\nIT Team",
    "Subject: Scheduled network upgrade\n\nHi all,\n\nThe network team will perform a planned upgrade on Sunday morning. Connectivity may be briefly interrupted. No action is needed from your side.\n\nRegards,\nIT Operations",
    "Subject: Monthly report submission\n\nHi all,\n\nPlease submit your monthly report by Friday using the internal reporting portal. The template and instructions are available on the shared drive.\n\nThank you for your cooperation.\nOperations Team",
    "Subject: Payroll processing schedule\n\nHello team,\n\nPayroll for this month will be processed on the regular schedule. Please make sure all timesheets are submitted before the deadline.\n\nRegards,\nHR Department",
    "Subject: Your payment receipt is attached\n\nHello,\n\nPlease find attached the receipt for your recent payment. This is for your records and no further action is required.\n\nThank you for your business.\nBilling Team",
    "Subject: Order confirmation and receipt\n\nHi,\n\nYour order has been confirmed and payment was received. The receipt is available in your account. If anything looks incorrect, please reply and we will review it.\n\nRegards,\nCustomer Care",
    "Subject: Payment received - thank you\n\nHello,\n\nWe have received your payment and applied it to your account. A receipt has been generated for your records. No reply is needed.\n\nThank you.\nAccounts",
    "Subject: Receipt for subscription renewal\n\nHello,\n\nYour subscription has been renewed and the receipt is ready. This confirmation is for your records only.\n\nRegards,\nMembership Team",
    "Subject: Contract renewal reminder\n\nHello,\n\nYour contract renewal documents are ready for review on the official portal at your convenience.\n\nThank you.\nLegal Department",
    "Subject: Travel reimbursement approved\n\nHello,\n\nYour travel reimbursement request has been approved and will be included in the next payment cycle. Contact finance with questions.\n\nThank you.\nFinance Team",
    "Subject: HR policy update\n\nHello everyone,\n\nA minor update to the remote work policy has been published on the internal portal. Please read it when convenient.\n\nThank you.\nHuman Resources",
    "Subject: Benefits enrollment reminder\n\nHello,\n\nThe benefits enrollment window remains open until the end of the month. Details are available on the internal HR portal.\n\nRegards,\nHR",
    "Subject: Performance review schedule\n\nHi,\n\nYour annual performance review has been scheduled. Please check the calendar invite and prepare your self-assessment.\n\nThank you.\nPeople Team",
    "Subject: Welcome to the team\n\nHello everyone,\n\nPlease join us in welcoming our new colleague who starts next Monday. An introduction session will be held in the afternoon.\n\nBest,\nTeam Lead",
    "Subject: Office closure for public holiday\n\nHi all,\n\nThe office will be closed on Monday for the public holiday. Normal operations resume on Tuesday. Enjoy the long weekend.\n\nAdministration",
    "Subject: Training session invitation\n\nHello,\n\nYou are invited to an internal training session next week. The agenda and materials are posted on the learning portal. Registration is optional.\n\nThanks,\nLearning Team",
    "Subject: Quarterly results shared\n\nHi team,\n\nThe quarterly results summary has been shared on the internal drive. Please review it before the next planning meeting.\n\nRegards,\nStrategy Office",
    "Subject: Vendor payment confirmation\n\nHello,\n\nThis confirms that the payment to our vendor for last month has been completed. The remittance advice is available in the finance archive.\n\nThank you.\nProcurement",
    "Subject: Account statement available\n\nHello,\n\nYour latest account statement is now available in the secure customer portal. Please log in at your convenience to view it.\n\nThank you.\nCustomer Service",
]

HARD_PHISH = [
    "Subject: Urgent: Verify your account to avoid suspension\n\nDear user,\nWe detected unusual sign-in activity. To keep access active, verify your account here:\nhttps://example.invalid/verify-account\n\nIf you do not verify within 24 hours, access may be suspended.\n\nSupport Team (Simulation)",
    "Subject: Action required: Outstanding payment of $100\n\nHello,\nYour payment of $100 is overdue. Please confirm your payment details immediately at:\nhttps://example.invalid/billing\n\nBilling Department (Simulation)",
    "Subject: You have won a prize - claim it now\n\nCongratulations!\nClaim your prize within 2 hours:\nhttps://example.invalid/claim-prize\n\nEnter your personal details to arrange delivery.\n\nCustomer Service (Simulation)",
    "Subject: Password expiration notice - action needed today\n\nDear employee,\nYour network password is scheduled to expire today. To avoid being locked out, update it immediately using the link below:\nhttps://example.invalid/password-reset\n\nThis request is time-sensitive.\n\nIT Helpdesk (Simulation)",
    "Subject: Your password will expire in 24 hours\n\nHello,\nYour account password expires soon. Please reset it now to avoid losing access:\nhttps://example.invalid/reset-password\n\nThank you.\nIT Support (Simulation)",
    "Subject: Action needed: reset your network password\n\nDear staff,\nA routine security check requires you to reset your network password today. Use this page:\nhttps://example.invalid/network-password\n\nFailure to comply may block your sign-in.\n\nHelpdesk (Simulation)",
    "Subject: Password reset requested for your account\n\nHello,\nA password reset was requested for your account. If you did not request it, secure your account here:\nhttps://example.invalid/password-change\n\nPlease act quickly.\n\nSecurity (Simulation)",
    "Subject: Security notice: change your password today\n\nHi,\nWe require all users to change their password today. Please do it here:\nhttps://example.invalid/change-password\n\nThis is mandatory.\n\nIT Security (Simulation)",
    "Subject: Your package could not be delivered\n\nHello,\nWe could not deliver your package because the address is incomplete. Update your delivery details here:\nhttps://example.invalid/delivery-confirm\n\nThe parcel will be returned within 24 hours.\n\nDelivery Service (Simulation)",
    "Subject: Security alert: re-enroll multi-factor authentication\n\nDear user,\nA policy update requires you to re-enroll multi-factor authentication:\nhttps://example.invalid/mfa-enroll\n\nIgnoring this may block your sign-in.\n\nSecurity Administration (Simulation)",
    "Subject: Unusual sign-in detected on your account\n\nHello,\nWe noticed a sign-in from an unrecognized device. Secure your account immediately:\nhttps://example.invalid/secure-account\n\nSecurity Team (Simulation)",
    "Subject: Your bank account has been limited\n\nDear customer,\nWe temporarily limited your account due to incomplete verification. Restore access by confirming details:\nhttps://example.invalid/restore-access\n\nBank Support (Simulation)",
    "Subject: Wire transfer confirmation needed\n\nHello,\nA pending wire transfer requires your confirmation. Review and approve it here:\nhttps://example.invalid/transfer-confirm\n\nThis must be done today.\n\nPayments Team (Simulation)",
    "Subject: Gift card reward waiting for you\n\nCongratulations!\nYou have been awarded a gift card. Select your option and provide details:\nhttps://example.invalid/gift-card\n\nThis offer is time limited.\n\nRewards (Simulation)",
    "Subject: Tax refund pending approval\n\nHello,\nA tax refund awaits your confirmation. Submit your banking details here:\nhttps://example.invalid/refund\n\nPlease respond within 24 hours.\n\nTax Office (Simulation)",
    "Subject: Document awaiting your signature\n\nHello,\nA document needs your electronic signature. Open it here:\nhttps://example.invalid/sign-document\n\nKindly complete this today.\n\nDocument Service (Simulation)",
    "Subject: Urgent request from your manager\n\nHi,\nI am in a meeting and need you to purchase gift cards for a client. Please handle this quickly and send me the codes.\n\nThanks,\nManager (Simulation)",
    "Subject: Invoice overdue - confirm payment details\n\nHello,\nYour invoice is overdue. To avoid penalties, confirm your payment information immediately:\nhttps://example.invalid/invoice-pay\n\nBilling (Simulation)",
    "Subject: Security alert - click to review activity\n\nDear user,\nA new security event requires your attention. Review it by signing in here:\nhttps://example.invalid/review-activity\n\nSecurity (Simulation)",
    "Subject: Shipping label payment required\n\nHello,\nYour parcel is on hold because the shipping label fee was not paid. Settle it here:\nhttps://example.invalid/label-fee\n\nCourier (Simulation)",
    "Subject: Shared document needs your review\n\nHello,\nA colleague shared an important document with you. Please sign in to review it today:\nhttps://example.invalid/view-doc\n\nDocument Service (Simulation)",
]

print('Loading replay dataset...')
ds = load_dataset('zefang-liu/phishing-email-dataset', split='train', cache_dir=CACHE)
def normalize(ex):
    text = ex.get('Email Text')
    label_str = str(ex.get('Email Type')).strip().lower()
    return {'text': '' if text is None else str(text), 'label': 1 if 'phish' in label_str else 0}
ds = ds.map(normalize, remove_columns=ds.column_names)
ds = ds.filter(lambda x: len(x['text'].strip()) > 10)
phish = ds.filter(lambda x: x['label'] == 1).shuffle(seed=11).select(range(600))
safe = ds.filter(lambda x: x['label'] == 0).shuffle(seed=11).select(range(600))

replay_rows = []
for row in list(phish) + list(safe):
    replay_rows.append({'text': row['text'], 'label': row['label'], 'distill_weight': 1.0})
replay_ds = Dataset.from_list(replay_rows).shuffle(seed=42)
# Eval diambil HANYA dari replay -> mengukur apakah pengetahuan lama tetap utuh
replay_split = replay_ds.train_test_split(test_size=0.1, seed=42)
train_replay = replay_split['train']
eval_ds = replay_split['test']

# SEMUA hard sample masuk training (tidak ada yang terbuang ke eval)
hard_rows = []
for t in HARD_LEGIT:
    hard_rows.append({'text': t, 'label': 0, 'distill_weight': 0.1})
for t in HARD_PHISH:
    hard_rows.append({'text': t, 'label': 1, 'distill_weight': 0.1})
hard_ds = Dataset.from_list(hard_rows)
train_ds = concatenate_datasets([train_replay, hard_ds]).shuffle(seed=42)
print('Train:', len(train_ds), '(replay', len(train_replay), '+ hard', len(hard_ds), ') Eval:', len(eval_ds))

print('Loading SecuriSense teacher + student...')
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, cache_dir=CACHE)
teacher = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, cache_dir=CACHE)
student = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, cache_dir=CACHE)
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
    def __init__(self, *args, teacher_model=None, alpha=0.3, temperature=2.0, **kwargs):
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
    output_dir=r'D:\phishing-email-ai\train-output-securisense-v2',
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
    remove_unused_columns=False,
    report_to='none',
    fp16=False,
    use_cpu=True,
)

trainer = DistillTrainer(
    model=student, teacher_model=teacher, alpha=0.3, temperature=2.0,
    args=args, train_dataset=train_tok, eval_dataset=eval_tok,
    processing_class=tokenizer,
    data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
    compute_metrics=compute_metrics,
)

print('Training v2...')
train_result = trainer.train()
metrics = trainer.evaluate()
print('Train:', train_result.metrics)
print('Eval:', metrics)

os.makedirs(OUT_DIR, exist_ok=True)
trainer.save_model(OUT_DIR)
tokenizer.save_pretrained(OUT_DIR)
with open(REPORT, 'w', encoding='utf-8') as f:
    json.dump({'strategy': ['all hard samples in train', 'more password/receipt variants',
                            'replay-only eval', 'LwF alpha=0.3', 'freeze bottom 6', 'lr=1e-5, 1 epoch'],
               'train_metrics': train_result.metrics, 'eval_metrics': metrics}, f, indent=2)
print('SAVED_TO', OUT_DIR)
print('REPORT', REPORT)
