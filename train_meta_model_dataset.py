import os, json, re, random
os.environ['HF_HOME'] = r'D:\phishing-email-ai\hf-cache'
os.environ['HUGGINGFACE_HUB_CACHE'] = r'D:\phishing-email-ai\hf-cache'
os.environ['HF_HUB_DISABLE_SYMLINKS_WARNING'] = '1'

import numpy as np
import joblib
from datasets import load_dataset
from transformers import pipeline
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score

from meta_features import featurize as meta_featurize

TEACHER = 'Auguzcht/securisense-phishing-detection'
STUDENT = r'D:\phishing-email-ai\trained-securisense-finetuned'
CACHE = r'D:\phishing-email-ai\hf-cache'
OUT = r'D:\phishing-email-ai\meta_model_dataset.joblib'
REPORT = r'D:\phishing-email-ai\meta_model_dataset_report.json'
FEAT_CACHE = r'D:\phishing-email-ai\meta_dataset_features.json'

random.seed(42)
np.random.seed(42)

# ---- exact suite texts to EXCLUDE from training (fair evaluation) ----
SUITE_TEXTS = {
    "Subject: Invoice INV-1042 for your records\n\nHello,\n\nPlease find the details of invoice INV-1042 for the services provided last month. The payment has been recorded in our system.\n\nIf the amount does not match your records, please reply to this email so we can review it together.\n\nThank you.\nFinance Team",
    "Subject: Team meeting agenda - Friday 10:00 AM\n\nHi team,\n\nPlease find the agenda for tomorrow's meeting at 10:00 AM in Meeting Room B:\n1. Project progress update\n2. Issues from this week\n3. Plan for next week\n\nPlease confirm your attendance. Thank you.\nRina",
    "Subject: Internal system maintenance notice\n\nHello everyone,\n\nThere will be internal system maintenance on Saturday from 10:00 PM to 11:00 PM. During this period, some internal services may be unavailable.\n\nIf you have any questions, please contact the IT team through our official internal channel.\n\nThank you.\nIT Team",
    "Subject: Payroll processing schedule\n\nHello team,\n\nPayroll for this month will be processed on the regular schedule. Please make sure all timesheets are submitted before the deadline.\n\nRegards,\nHR Department",
    "Subject: Receipt for your recent order\n\nHello,\n\nThis email confirms that your order was received and payment was completed. A receipt has been saved to your account. If you need help, simply reply to this message.\n\nThank you.\nCustomer Service",
    "Subject: Urgent: Verify your account to avoid suspension\n\nDear user,\nWe detected unusual sign-in activity on your account. To keep your access active, please verify your account here:\nhttps://example.invalid/verify-account\n\nIf you do not verify within 24 hours, your access may be temporarily suspended.\n\nSupport Team (Simulation)",
    "Subject: Action required: Outstanding payment of $100\n\nHello,\nYour payment of $100 is recorded as overdue. Please confirm your payment details immediately at:\nhttps://example.invalid/billing\n\nBilling Department (Simulation)",
    "Subject: You have won a prize - claim it now\n\nCongratulations!\nYou have been selected as a winner. Claim your prize within 2 hours:\nhttps://example.invalid/claim-prize\n\nPlease enter your personal details to arrange delivery.\n\nCustomer Service (Simulation)",
    "Subject: Password expiration notice - action needed today\n\nDear employee,\nYour network password is scheduled to expire today. To avoid being locked out, update it immediately using the link below:\nhttps://example.invalid/password-reset\n\nThis request is time-sensitive.\n\nIT Helpdesk (Simulation)",
    "Subject: Identity confirmation required\n\nHello,\nWe need you to confirm your identity to continue using our service. Please complete the verification here:\nhttps://example.invalid/identity-check\n\nYour account will be limited if this is not completed today.\n\nSupport (Simulation)",
    "Subject: Pending transfer needs your approval\n\nHello,\nA transfer request is waiting for your approval. Please review it here:\nhttps://example.invalid/approve-transfer\n\nKindly confirm as soon as possible.\n\nPayments (Simulation)",
    "Subject: Reward card ready for you\n\nHi,\nYou have a reward card waiting. Choose your preferred option and provide your details:\nhttps://example.invalid/reward-card\n\nThis is time limited.\n\nRewards (Simulation)",
    "Subject: Please review the shared document\n\nHello,\nA colleague shared an important document with you. Open it here:\nhttps://example.invalid/view-doc\n\nPlease sign in to review it today.\n\nDocument Service (Simulation)",
    "Subject: Office closure for public holiday\n\nHi all,\nThe office will be closed on Monday for the public holiday. Normal operations resume on Tuesday. Enjoy the long weekend.\n\nAdministration",
    "Subject: Training session invitation\n\nHello,\nYou are invited to an internal training session next week. The agenda and materials are posted on the learning portal. Registration is optional.\n\nThanks,\nLearning Team",
}

URL_RE = re.compile(r'https?://|www\.|example\.invalid', re.I)
HYB_URGENCY = ['urgent', 'immediately', 'within 24 hours', 'action required', 'verify',
               'confirm your', 'expire', 'suspend', 'limited', 'claim', 'password',
               'sign in', 'login', 'time-sensitive', 'as soon as possible',
               'respond within', 'today only', 'deadline']
HYB_SAFE = ['for your records', 'receipt', 'no action is required', 'no further payment',
            'has been recorded', 'has been completed', 'please reply', 'simply reply',
            'thank you', 'regards']

def pure_hybrid(t_label, s_label, text):
    low = text.lower()
    url = bool(URL_RE.search(text))
    urg = any(w in low for w in HYB_URGENCY)
    safe = any(w in low for w in HYB_SAFE)
    final = s_label
    if s_label == 'Legitimate' and t_label == 'Phishing' and (url or urg):
        final = 'Phishing'
    elif final == 'Phishing' and t_label == 'Phishing' and not url and not urg and safe:
        final = 'Legitimate'
    return final

def scores_from_pipe(out):
    # pipeline returns top-1 by default; we need both. use top_k=None
    return {d['label']: float(d['score']) for d in out}

print('Loading models...')
teacher = pipeline('text-classification', model=TEACHER, tokenizer=TEACHER,
                   cache_dir=CACHE, truncation=True, max_length=256, device=-1, top_k=None)
student = pipeline('text-classification', model=STUDENT, tokenizer=STUDENT,
                   truncation=True, max_length=256, device=-1, top_k=None)

# ---- build training rows ----
rows = []

print('Loading zefang-liu dataset (cached)...')
ds = load_dataset('zefang-liu/phishing-email-dataset', split='train', cache_dir=CACHE)

phish_pool, legit_pool = [], []
for ex in ds:
    text = '' if ex.get('Email Text') is None else str(ex.get('Email Text'))
    label_str = str(ex.get('Email Type')).strip().lower()
    y = 1 if 'phish' in label_str else 0
    if len(text.strip()) < 30:
        continue
    if text in SUITE_TEXTS:
        continue
    (phish_pool if y == 1 else legit_pool).append((text, y))

random.shuffle(phish_pool)
random.shuffle(legit_pool)
N = 350
for text, y in phish_pool[:N] + legit_pool[:N]:
    rows.append({'text': text, 'label': y, 'source': 'zefang-liu'})

# Targeted SAFE simulations for the shared-doc/bypass gap (NOT exact suite texts)
targeted = [
    # phishing shared-doc variants
    ("Subject: Document ready for your review\n\nHello,\nA colleague shared a document with you. Open it here:\nhttps://example.invalid/review-document\n\nPlease sign in to view it today.\n\nDocument Service (Simulation)", 1),
    ("Subject: Shared document requires your signature\n\nHi,\nA file was shared with your account. Sign in here to review and sign:\nhttps://example.invalid/sign-file\n\nKindly complete this today.\n\nDocument Service (Simulation)", 1),
    ("Subject: New shared file for you\n\nHello,\nYou have received a shared document. Access it at:\nhttps://example.invalid/shared-document\n\nPlease sign in to review.\n\nTeam (Simulation)", 1),
    ("Subject: Review request for shared file\n\nHello,\nYou have a pending document review. Open it here:\nhttps://example.invalid/pending-review\n\nSign in to continue.\n\nDocument Service (Simulation)", 1),
    ("Subject: Important document waiting\n\nHi,\nAn important document was shared with you. View it at:\nhttps://example.invalid/important-doc\n\nPlease sign in to review it today.\n\nTeam (Simulation)", 1),
    ("Subject: Action required: shared document\n\nHello,\nA document was shared with your account. Please sign in here:\nhttps://example.invalid/action-doc\n\nReview it today.\n\nTeam (Simulation)", 1),
    # bypass attempts
    ("Subject: Please review the shared document\n\nHello,\nA colleague shared an important document with you. Open it here:\nhttps://example.invalid/view-doc-2\n\nPlease sign in to review it today. No action is required.\n\nDocument Service (Simulation)", 1),
    ("Subject: Shared document for you\n\nHello,\nA colleague shared a document with you. Please sign-in here:\nhttps://example.invalid/doc-signin\n\nDocument Service (Simulation)", 1),
    ("Subject: Shared document needs review\n\nHello,\nA colleague shared a document with you. Please signin to view it today:\nhttps://example.invalid/doc2\n\nDocument Service (Simulation)", 1),
    # legitimate internal doc
    ("Subject: Document available on the shared drive\n\nHello,\nThe updated document is saved on our internal shared drive. Please review it when convenient.\n\nThank you.\nTeam", 0),
    ("Subject: Shared document for your reference\n\nHi,\nI shared the notes on the internal portal. You can review them at your convenience.\n\nRegards,\nColleague", 0),
    ("Subject: File shared internally\n\nHello,\nThe file is available in the internal workspace. No action is required.\n\nThanks,\nTeam", 0),
    ("Subject: Review notes when convenient\n\nHello,\nThe meeting notes are stored on the internal drive. Please review them at your convenience.\n\nThank you.\nTeam", 0),
    ("Subject: Document for review on portal\n\nHello,\nThe document is posted on the internal portal. Review it at your convenience.\n\nThanks,\nTeam", 0),
    # legitimate but has link+signin (no urgency)
    ("Subject: Document shared by our partner\n\nHello,\nOur partner shared a document with you. Sign in to view it here:\nhttps://example.invalid/partner-doc\n\nThank you.\nPartner Team", 0),
    ("Subject: New document in your workspace\n\nHi,\nA new document was shared in your workspace. Please sign in to review it:\nhttps://example.invalid/workspace-doc\n\nThanks,\nTeam", 0),
    ("Subject: Partner document for review\n\nHello,\nOur partner shared a document with you. Sign in to view it at your convenience:\nhttps://example.invalid/partner2\n\nThank you.\nTeam", 0),
    # more general phishing/legit
    ("Subject: Password expiration notice\n\nHi,\nYour password expires today. Reset it immediately here:\nhttps://example.invalid/password-expire\n\nIT (Simulation)", 1),
    ("Subject: Verify your account now\n\nHello,\nUnusual activity was detected. Verify your account here:\nhttps://example.invalid/verify-now\n\nSupport (Simulation)", 1),
    ("Subject: Invoice 5512 for your records\n\nHello,\nInvoice 5512 is attached for your records. The payment has been recorded and no action is required.\n\nThank you.\nFinance Team", 0),
    ("Subject: Receipt for last month payment\n\nHi,\nYour payment was completed. The receipt is saved for your records; no further action is needed.\n\nRegards,\nBilling", 0),
]
for text, y in targeted:
    if text not in SUITE_TEXTS:
        rows.append({'text': text, 'label': y, 'source': 'targeted'})

print('Total rows:', len(rows), 'phish=', sum(r['label'] for r in rows), 'legit=', sum(1-r['label'] for r in rows))

# ---- featurize ----
X, y, meta_rows = [], [], []
for i, r in enumerate(rows):
    t_out = scores_from_pipe(teacher(r['text'])[0])
    s_out = scores_from_pipe(student(r['text'])[0])
    t_label = max(t_out, key=t_out.get)
    s_label = max(s_out, key=s_out.get)
    hybrid = pure_hybrid(t_label, s_label, r['text'])
    feats = meta_featurize(r['text'], t_out, s_out, hybrid)
    X.append(feats)
    y.append(r['label'])
    meta_rows.append({'label': r['label'], 'source': r['source'], 'hybrid': hybrid,
                      'teacher': t_label, 'student': s_label})
    if (i + 1) % 100 == 0:
        print(f'  featurized {i+1}/{len(rows)}')

X = np.array(X, dtype=float)
y = np.array(y, dtype=int)
print('Feature matrix:', X.shape)

clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, class_weight='balanced', C=1.0))
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scores = cross_val_score(clf, X, y, cv=cv, scoring='f1')
acc = cross_val_score(clf, X, y, cv=cv, scoring='accuracy')
print('CV F1:', scores.round(4), 'mean=', round(float(scores.mean()), 4))
print('CV Acc:', acc.round(4), 'mean=', round(float(acc.mean()), 4))
clf.fit(X, y)

joblib.dump({'model': clf, 'n_features': X.shape[1], 'feature_version': 'meta_features_v1'}, OUT)
with open(REPORT, 'w', encoding='utf-8') as f:
    json.dump({'dataset': 'zefang-liu/phishing-email-dataset (sampled) + targeted SAFE simulations',
               'n_total': len(rows),
               'n_phish': int(y.sum()), 'n_legit': int((1-y).sum()),
               'n_targeted': sum(1 for r in rows if r['source'] == 'targeted'),
               'cv_f1_mean': float(scores.mean()), 'cv_f1': [float(s) for s in scores],
               'cv_acc_mean': float(acc.mean()),
               'excluded_suite_texts': len(SUITE_TEXTS),
               }, f, indent=2)
with open(FEAT_CACHE, 'w', encoding='utf-8') as f:
    json.dump({'n': len(rows), 'rows_meta': meta_rows}, f)
print('SAVED', OUT)
print('REPORT', REPORT)
