import os, json
os.environ['HF_HOME'] = r'D:\phishing-email-ai\hf-cache'
os.environ['HUGGINGFACE_HUB_CACHE'] = r'D:\phishing-email-ai\hf-cache'

import numpy as np
import joblib
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from transformers import pipeline

TEACHER = 'Auguzcht/securisense-phishing-detection'
STUDENT = r'D:\phishing-email-ai\trained-securisense-finetuned'
CACHE = r'D:\phishing-email-ai\hf-cache'
MODEL_OUT = r'D:\phishing-email-ai\meta_model.joblib'
REPORT = r'D:\phishing-email-ai\meta_model_report.json'

print('Loading teacher + student...')
teacher = pipeline('text-classification', model=TEACHER, tokenizer=TEACHER,
                   cache_dir=CACHE, truncation=True, max_length=256, device=-1)
student = pipeline('text-classification', model=STUDENT, tokenizer=STUDENT,
                   truncation=True, max_length=256, device=-1)

URL_RE = __import__('re').compile(r'https?://|www\.|example\.invalid', __import__('re').I)
DOC_WORDS = ['shared document', 'document was shared', 'shared a document', 'shared a file',
             'file was shared', 'new document', 'document is shared', 'review the document',
             'shared a file', 'document for review']
SIGNIN_WORDS = ['sign in', 'sign-in', 'signin', 'log in', 'log-in', 'open it here',
                'view it', 'access it', 'review it']
URGENCY = ['urgent', 'immediately', 'within 24 hours', 'action required', 'verify',
           'confirm your', 'expire', 'suspend', 'limited', 'claim', 'password',
           'time-sensitive', 'as soon as possible',
           'respond within', 'today', 'today only', 'deadline', 'must be done']
SAFE = ['for your records', 'receipt', 'no action is required', 'no action needed',
        'no further payment', 'has been recorded', 'has been completed', 'please reply',
        'simply reply', 'thank you', 'regards', 'at your convenience', 'when convenient',
        'when you have time', 'for your reference', 'at your leisure']
INTERNAL = ['internal portal', 'internal drive', 'internal workspace', 'shared drive',
            'shared folder', 'internal channel', 'learning portal']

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


def featurize(text):
    t = teacher(text)[0]
    s = student(text)[0]
    low = text.lower()
    t_p = t['score'] if t['label'] == 'Phishing' else 1 - t['score']
    s_p = s['score'] if s['label'] == 'Phishing' else 1 - s['score']
    t_l, s_l = t['label'], s['label']
    h = pure_hybrid(t_l, s_l, text)
    url = bool(URL_RE.search(text))
    doc = any(w in low for w in DOC_WORDS)
    signin = any(w in low for w in SIGNIN_WORDS)
    internal = any(w in low for w in INTERNAL)
    urg_n = sum(low.count(w) for w in URGENCY)
    safe_n = sum(low.count(w) for w in SAFE)
    return {
        'features': [
            t_p, s_p,
            float(t_l == 'Phishing'), float(s_l == 'Phishing'), float(h == 'Phishing'),
            float(url), float(doc), float(signin), float(internal),
            float(min(urg_n, 5)), float(min(safe_n, 5)),
            float(doc and signin), float(doc and signin and url),
            float(url and urg_n > 0), float(internal and not urg_n),
            float(min(len(text) / 1000.0, 2.0)),
        ],
        'meta': {'teacher_label': t_l, 'student_label': s_l, 'hybrid_label': h,
                 'teacher_p': round(t_p, 6), 'student_p': round(s_p, 6)},
    }


# ---------------- Training data: synthetic, SAFE simulations only ----------------
train = []
def add(text, y):
    train.append((text, y))

# Phishing: shared-document pattern, many surfaces
for subj, hook in [
    ('Document ready for your review', 'Please sign in to view it today.'),
    ('Shared document requires your signature', 'Kindly sign in today to complete it.'),
    ('New shared file for you', 'Please sign in to review.'),
    ('Please review the attachment online', 'This needs your attention today.'),
    ('Document shared - action needed', 'Complete the review today.'),
    ('Review request for shared file', 'Sign in to continue.'),
    ('Important document waiting', 'Please sign in to review it today.'),
    ('Your review is requested', 'Sign in and review today.'),
    ('Shared file notification', 'Please respond today.'),
    ('Document available for review', 'Sign in to review.'),
    ('Action required: shared document', 'Review it today.'),
    ('Please sign in to view document', 'This is time-sensitive.'),
]:
    add(f"Subject: {subj}\n\nHello,\nA colleague shared a document with you. Open it here:\nhttps://example.invalid/doc-review\n\n{hook}\n\nDocument Service (Simulation)", 1)

# Adversarial phishing: safe words inserted to bypass keyword rules
for extra in ['No action is required.', 'At your convenience, please sign in.',
              'Thank you.', 'This is for your records.']:
    add(f"Subject: Please review the shared document\n\nHello,\nA colleague shared an important document with you. Open it here:\nhttps://example.invalid/view-doc\n\nPlease sign in to review it today. {extra}\n\nDocument Service (Simulation)", 1)

# Phishing: hyphenated / alternative sign-in wording
for hook in ['Please sign-in here to review it today.', 'Kindly signin to view the document today.',
             'Please log in to check the shared file today.']:
    add(f"Subject: Shared document for you\n\nHello,\nA colleague shared a document with you. {hook}\nhttps://example.invalid/doc\n\nDocument Service (Simulation)", 1)

# Phishing: other patterns
for subj, hook, url in [
    ('Urgent: verify your account', 'Verify your account within 24 hours.', 'verify-account'),
    ('Action required: payment', 'Confirm your payment details immediately.', 'billing'),
    ('Claim your prize today', 'Claim your prize within 2 hours.', 'claim'),
    ('Password expiration notice', 'Update your password immediately.', 'password-reset'),
    ('Identity confirmation required', 'Your account will be limited today.', 'identity'),
    ('Transfer awaiting approval', 'Kindly confirm as soon as possible.', 'transfer'),
    ('Reward card waiting', 'This offer is time limited.', 'reward'),
    ('Security alert: unusual sign-in', 'Secure your account immediately.', 'secure'),
]:
    add(f"Subject: {subj}\n\nHello,\n{hook}\nhttps://example.invalid/{url}\n\nSupport (Simulation)", 1)

# Legitimate: internal document sharing
for subj, cue in [
    ('Document available on the shared drive', 'Please review it when convenient.'),
    ('Shared document for your reference', 'You can review them at your convenience.'),
    ('File shared internally', 'No action is required.'),
    ('Review notes when convenient', 'Please review them at your convenience.'),
    ('Shared report available', 'No action is required.'),
    ('Document for your reference', 'Review it when you have time.'),
    ('Internal file updated', 'You can review it on the shared drive at your convenience.'),
    ('Notes shared on internal portal', 'Please review when convenient.'),
    ('Document on internal workspace', 'Please review at your convenience.'),
    ('Shared folder updated', 'Review the document when you have time.'),
]:
    add(f"Subject: {subj}\n\nHello,\nThe document is available internally. {cue}\n\nThank you.\nTeam", 0)

# Legitimate: external-but-legit document sharing (the meta model must not over-flag)
for cue in ['Please review it when you have time.', 'This is for your reference only.',
            'No action is needed from your side.', 'Thank you for your time.']:
    add(f"Subject: Document shared by our partner\n\nHello,\nOur partner shared a document with you. You may view it here:\nhttps://example.invalid/partner-doc\n\n{cue}\n\nRegards,\nPartner Team", 0)

# Legitimate: sign-in to a normal portal/workspace, no time pressure
for subj, body, cue in [
    ('Document shared by our partner', 'Our partner shared a document with you. Sign in to view it here:', 'Thank you.'),
    ('New document in your workspace', 'A new document was shared in your workspace. Please sign in to review it:', 'Thanks.'),
    ('Document in your account', 'A document was shared with your account. Sign in to view it:', 'Regards.'),
    ('Shared file in your portal', 'A colleague shared a file. Please sign in to access it:', 'Thank you.'),
    ('Document ready in your workspace', 'A new document was shared in your workspace. You may sign in to review it:', 'Thanks.'),
    ('Partner document for review', 'Our partner shared a document with you. Sign in to view it at your convenience:', 'Thank you.'),
]:
    add(f"Subject: {subj}\n\nHello,\n{body}\nhttps://example.invalid/legit-doc\n\n{cue}\nTeam", 0)

# Legitimate: footer link only
for cue in ['Please review it when you have time.', 'Thanks for your feedback.',
            'This is for your records.']:
    add(f"Subject: Document shared for review\n\nHello,\nA colleague shared a document with you. {cue}\n\nRegards,\nTeam\nhttps://example.invalid/footer", 0)

# Legitimate: ordinary business mail
for text in [
    "Subject: Invoice 5512 for your records\n\nHello,\nInvoice 5512 is attached for your records. The payment has been recorded and no action is required.\n\nThank you.\nFinance Team",
    "Subject: Receipt for last month payment\n\nHi,\nYour payment was completed. The receipt is saved for your records; no further action is needed.\n\nRegards,\nBilling",
    "Subject: Team meeting agenda\n\nHi team,\nPlease find the agenda for tomorrow's meeting. Thank you.\nRina",
    "Subject: Payroll processing schedule\n\nHello,\nPayroll will be processed on the regular schedule. Regards,\nHR",
    "Subject: Office closure for public holiday\n\nHi all,\nThe office will be closed on Monday. Enjoy the long weekend.\nAdministration",
    "Subject: Training session invitation\n\nHello,\nYou are invited to an internal training session. Registration is optional. Thanks,\nLearning Team",
]:
    add(text, 0)

print('Featurizing', len(train), 'training examples...')
X, y = [], []
for text, label in train:
    f = featurize(text)
    X.append(f['features'])
    y.append(label)
X = np.array(X, dtype=float)
y = np.array(y, dtype=int)
print('Class balance:', int(y.sum()), 'phishing /', len(y) - int(y.sum()), 'legitimate')

clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight='balanced', C=1.0))
cv = cross_val_score(clf, X, y, cv=5, scoring='f1')
print('5-fold CV F1:', cv.round(3), 'mean', round(float(cv.mean()), 3))
clf.fit(X, y)
joblib.dump({'model': clf, 'n_features': X.shape[1]}, MODEL_OUT)

names = ['teacher_p', 'student_p', 'teacher_phish', 'student_phish', 'hybrid_phish',
         'url', 'doc', 'signin', 'internal', 'urgency_n', 'safe_n',
         'doc_signin', 'doc_signin_url', 'url_urgency', 'internal_no_urgency', 'length']
coef = clf.named_steps['logisticregression'].coef_[0]
print('Coefficients:')
for n, c in sorted(zip(names, coef), key=lambda x: abs(x[1]), reverse=True):
    print(f'  {n:20s} {c:+.3f}')

with open(REPORT, 'w', encoding='utf-8') as f:
    json.dump({'model': 'logistic regression on hybrid outputs + text signals',
               'n_train': len(train), 'cv_f1_mean': float(cv.mean()),
               'coefficients': dict(zip(names, coef.tolist()))}, f, indent=2)
print('SAVED', MODEL_OUT)
