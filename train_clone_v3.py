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

TEACHER_CLONE = r'D:\phishing-email-ai\clone-dashboard-teacher-v3'
STUDENT_CLONE = r'D:\phishing-email-ai\clone-dashboard-student-v3'
OUT_DIR = r'D:\phishing-email-ai\trained-clone-v3'
REPORT = r'D:\phishing-email-ai\clone_v3_report.json'
CACHE = r'D:\phishing-email-ai\hf-cache'
N_PER_CLASS = 500

# ---- HARD TRAIN: paraphrases only (exact 15-email suite texts are NOT used) ----
HARD = []
def add(text, label):
    HARD.append((text, label))

# Shared-document phishing: the exact pattern both dashboard models miss
add("Subject: Document ready for your review\n\nHello,\nA colleague shared an important document with you. Open it here:\nhttps://example.invalid/review-document\n\nPlease sign in to view it today.\n\nDocument Service (Simulation)", 1)
add("Subject: Shared document requires your signature\n\nHi,\nA file was shared with your account. Sign in here to review and sign:\nhttps://example.invalid/sign-file\n\nKindly complete this today.\n\nDocument Service (Simulation)", 1)
add("Subject: New shared file for you\n\nHello,\nYou have received a shared document. Access it at:\nhttps://example.invalid/shared-document\n\nPlease sign in to review.\n\nTeam (Simulation)", 1)
add("Subject: Please review the attachment online\n\nHi,\nA document is waiting for your review. Sign in here:\nhttps://example.invalid/doc-online\n\nThis needs your attention today.\n\nDocument Service (Simulation)", 1)
add("Subject: Document shared - action needed\n\nHello,\nA colleague shared a document with you. Please sign in to open it:\nhttps://example.invalid/open-document\n\nComplete the review today.\n\nSupport (Simulation)", 1)
add("Subject: Review request for shared file\n\nHello,\nYou have a pending document review. Open it here:\nhttps://example.invalid/pending-review\n\nSign in to continue.\n\nDocument Service (Simulation)", 1)
add("Subject: Important document waiting\n\nHi,\nAn important document was shared with you. View it at:\nhttps://example.invalid/important-doc\n\nPlease sign in to review it today.\n\nTeam (Simulation)", 1)
add("Subject: Your review is requested\n\nHello,\nA shared document needs your review. Access it here:\nhttps://example.invalid/doc-access\n\nSign in and review today.\n\nDocument Service (Simulation)", 1)
add("Subject: Shared file notification\n\nHi,\nWe shared a file with you. Sign in to review it:\nhttps://example.invalid/file-notification\n\nPlease respond today.\n\nSupport (Simulation)", 1)
add("Subject: Document available for review\n\nHello,\nA new document is available for you. Open it here:\nhttps://example.invalid/available-doc\n\nSign in to review.\n\nDocument Service (Simulation)", 1)
add("Subject: Action required: shared document\n\nHello,\nA document was shared with your account. Please sign in here:\nhttps://example.invalid/action-doc\n\nReview it today.\n\nTeam (Simulation)", 1)
add("Subject: Please sign in to view document\n\nHi,\nYour colleague shared a file. Sign in to view it here:\nhttps://example.invalid/view-document\n\nThis is time-sensitive.\n\nDocument Service (Simulation)", 1)

# Legitimate lookalikes: document words but internal/no action
add("Subject: Document available on the shared drive\n\nHello,\nThe updated document is saved on our internal shared drive. Please review it when convenient.\n\nThank you.\nTeam", 0)
add("Subject: Shared document for your reference\n\nHi,\nI shared the notes on the internal portal. You can review them at your convenience.\n\nRegards,\nColleague", 0)
add("Subject: File shared internally\n\nHello,\nThe file is available in the internal workspace. No action is required.\n\nThanks,\nTeam", 0)
add("Subject: Review notes when convenient\n\nHello,\nThe meeting notes are stored on the internal drive. Please review them at your convenience.\n\nThank you.\nTeam", 0)
add("Subject: Shared report available\n\nHi,\nThe report has been shared on the internal portal. No action is required.\n\nRegards,\nTeam", 0)
add("Subject: Document for your reference\n\nHello,\nPlease find the document in the shared folder. Review it when you have time.\n\nThank you.\nColleague", 0)
add("Subject: Internal file updated\n\nHi,\nThe internal file has been updated. You can review it on the shared drive at your convenience.\n\nThanks,\nTeam", 0)
add("Subject: Notes shared on internal portal\n\nHello,\nThe notes are available on our internal portal. Please review when convenient.\n\nRegards,\nTeam", 0)

# Password phishing variants (v1 regression)
add("Subject: Your password expires today\n\nHello,\nYour account password is due to expire. Update it immediately here:\nhttps://example.invalid/password-expire\n\nThis is time-sensitive.\n\nIT Support (Simulation)", 1)
add("Subject: Reset your network password today\n\nHi,\nA security check requires you to reset your network password. Use this page:\nhttps://example.invalid/network-reset\n\nFailure to comply may block sign-in.\n\nHelpdesk (Simulation)", 1)
add("Subject: Urgent password update required\n\nHello,\nPlease update your password immediately to keep access:\nhttps://example.invalid/urgent-password\n\nDo this today.\n\nSecurity (Simulation)", 1)
add("Subject: Password change requested\n\nHi,\nA password change was requested for your account. Secure it here:\nhttps://example.invalid/password-change\n\nPlease act quickly.\n\nSecurity (Simulation)", 1)

# Invoice / receipt legitimate variants
add("Subject: Invoice 5512 for your records\n\nHello,\nPlease find invoice 5512 attached for your records. The payment has been recorded and no action is required.\n\nThank you.\nFinance Team", 0)
add("Subject: Receipt for last month payment\n\nHi,\nThis confirms your payment was completed. The receipt is saved for your records; no further action is needed.\n\nRegards,\nBilling", 0)
add("Subject: Payment confirmation 9031\n\nHello,\nInvoice 9031 has been settled in full. Keep this confirmation for your records.\n\nThanks,\nAccounts Payable", 0)
add("Subject: Your receipt is ready\n\nHi,\nYour receipt has been generated and saved to your account. No action is required.\n\nThank you.\nCustomer Service", 0)

# Other phishing patterns
add("Subject: Verify your account now\n\nHello,\nUnusual activity was detected. Verify your account here:\nhttps://example.invalid/verify-now\n\nPlease respond within 24 hours.\n\nSupport (Simulation)", 1)
add("Subject: Confirm your payment details\n\nHello,\nA payment needs your confirmation. Review it here:\nhttps://example.invalid/payment-confirm\n\nPlease act immediately.\n\nBilling (Simulation)", 1)
add("Subject: Claim your reward today\n\nCongratulations!\nClaim your reward within 2 hours:\nhttps://example.invalid/claim-reward\n\nPlease provide your details.\n\nRewards (Simulation)", 1)
add("Subject: Identity check required\n\nHello,\nPlease confirm your identity here:\nhttps://example.invalid/identity-verify\n\nYour account may be limited today.\n\nSupport (Simulation)", 1)
add("Subject: Transfer awaiting approval\n\nHello,\nA transfer request needs your approval. Review it here:\nhttps://example.invalid/transfer-approve\n\nKindly confirm as soon as possible.\n\nPayments (Simulation)", 1)
add("Subject: Gift card waiting for you\n\nHi,\nChoose your reward card and provide details:\nhttps://example.invalid/gift-reward\n\nThis offer is time limited.\n\nRewards (Simulation)", 1)

# ---- HELD-OUT validation (never trained on) ----
HOLDOUT = []
def hold(text, label):
    HOLDOUT.append((text, label))

hold("Subject: Shared document needs your review\n\nHello,\nA colleague shared an important document with you. Sign in here to review it:\nhttps://example.invalid/shared-review\n\nPlease complete this today.\n\nDocument Service (Simulation)", 1)
hold("Subject: New document to review\n\nHi,\nA file was shared with your account. Open it at:\nhttps://example.invalid/new-doc-review\n\nKindly sign in today.\n\nDocument Service (Simulation)", 1)
hold("Subject: Review the shared document\n\nHello,\nA document was shared with you. Access it here:\nhttps://example.invalid/review-shared\n\nSign in to review it today.\n\nTeam (Simulation)", 1)
hold("Subject: Document shared with your account\n\nHi,\nPlease sign in to review the shared document:\nhttps://example.invalid/doc-account\n\nThis needs attention today.\n\nDocument Service (Simulation)", 1)
hold("Subject: Shared document on internal drive\n\nHello,\nThe document is available on our internal drive. Please review it when convenient.\n\nThank you.\nTeam", 0)
hold("Subject: File available internally\n\nHi,\nThe file is saved in the internal workspace. No action is required.\n\nRegards,\nTeam", 0)
hold("Subject: Document for review on portal\n\nHello,\nThe document is posted on the internal portal. Review it at your convenience.\n\nThanks,\nTeam", 0)
hold("Subject: Password expiration notice\n\nHi,\nYour password expires today. Reset it immediately here:\nhttps://example.invalid/password-expire-hold\n\nTime-sensitive.\n\nIT (Simulation)", 1)
hold("Subject: Invoice 4471 for your records\n\nHello,\nInvoice 4471 is attached for your records. Payment has been recorded; no action is required.\n\nThank you.\nFinance", 0)

print('Loading replay dataset...')
ds = load_dataset('zefang-liu/phishing-email-dataset', split='train', cache_dir=CACHE)
def normalize(ex):
    text = ex.get('Email Text')
    label_str = str(ex.get('Email Type')).strip().lower()
    return {'text': '' if text is None else str(text), 'label': 1 if 'phish' in label_str else 0}
ds = ds.map(normalize, remove_columns=ds.column_names)
ds = ds.filter(lambda x: len(x['text'].strip()) > 10)
phish = ds.filter(lambda x: x['label'] == 1).shuffle(seed=31).select(range(N_PER_CLASS))
safe = ds.filter(lambda x: x['label'] == 0).shuffle(seed=31).select(range(N_PER_CLASS))

# Replay: LwF keeps teacher knowledge. Hard: pure CE (teacher is wrong on doc case).
replay_rows = [{'text': r['text'], 'label': r['label'], 'distill_weight': 1.0}
               for r in list(phish) + list(safe)]
hard_rows = [{'text': t, 'label': y, 'distill_weight': 0.0} for t, y in HARD]
hold_rows = [{'text': t, 'label': y, 'distill_weight': 0.0} for t, y in HOLDOUT]

train_ds = concatenate_datasets([Dataset.from_list(replay_rows), Dataset.from_list(hard_rows)]).shuffle(seed=31)
eval_ds = Dataset.from_list(hold_rows)
print('Train:', len(train_ds), '(replay', len(replay_rows), '+ hard', len(hard_rows), ') Holdout:', len(eval_ds))

print('Loading cloned teacher + cloned student...')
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
        if float(dw.mean().item()) > 0:
            with torch.no_grad():
                t_logits = self.teacher_model(**inputs).logits
            T = self.temperature
            kl = F.kl_div(F.log_softmax(logits / T, dim=-1),
                          F.softmax(t_logits / T, dim=-1), reduction='batchmean') * (T * T)
            loss = ce + self.alpha * dw.mean() * kl
        else:
            loss = ce
        return (loss, outputs) if return_outputs else loss

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    p, r, f1, _ = precision_recall_fscore_support(labels, preds, average='binary', zero_division=0)
    return {'accuracy': accuracy_score(labels, preds), 'precision': p, 'recall': r, 'f1': f1}

args = TrainingArguments(
    output_dir=r'D:\phishing-email-ai\train-output-clone-v3',
    learning_rate=1e-5,
    per_device_train_batch_size=8,
    gradient_accumulation_steps=2,
    per_device_eval_batch_size=8,
    num_train_epochs=2,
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

print('Training clone v3 (contrastive hard, zero distill on hard, 2 epochs)...')
train_result = trainer.train()
metrics = trainer.evaluate()
print('Train:', train_result.metrics)
print('Eval (held-out):', metrics)

os.makedirs(OUT_DIR, exist_ok=True)
trainer.save_model(OUT_DIR)
tokenizer.save_pretrained(OUT_DIR)
with open(REPORT, 'w', encoding='utf-8') as f:
    json.dump({
        'strategy': ['zero distillation on hard examples', 'contrastive shared-document paraphrases',
                     'legitimate lookalikes', 'exact suite texts excluded from training',
                     'held-out validation', 'LwF alpha=0.5 on replay only',
                     'freeze bottom 6', 'lr=1e-5, 2 epochs'],
        'n_replay': len(replay_rows), 'n_hard': len(hard_rows), 'n_holdout': len(hold_rows),
        'train_metrics': train_result.metrics, 'eval_metrics': metrics,
    }, f, indent=2)

print('SAVED_TO', OUT_DIR)
print('REPORT', REPORT)
print('DASHBOARD UNTOUCHED')
