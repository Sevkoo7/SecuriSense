import os, re, json
os.environ['HF_HOME'] = r'D:\phishing-email-ai\hf-cache'
os.environ['HUGGINGFACE_HUB_CACHE'] = r'D:\phishing-email-ai\hf-cache'

import numpy as np
import joblib
from transformers import pipeline

TEACHER = 'Auguzcht/securisense-phishing-detection'
STUDENT = r'D:\phishing-email-ai\trained-securisense-finetuned'
CACHE = r'D:\phishing-email-ai\hf-cache'

teacher = pipeline('text-classification', model=TEACHER, tokenizer=TEACHER,
                   cache_dir=CACHE, truncation=True, max_length=256, device=-1)
student = pipeline('text-classification', model=STUDENT, tokenizer=STUDENT,
                   truncation=True, max_length=256, device=-1)
bundle = joblib.load(r'D:\phishing-email-ai\meta_model.joblib')
clf = bundle['model']

URL_RE = re.compile(r'https?://|www\.|example\.invalid', re.I)
DOC_WORDS = ['shared document', 'document was shared', 'shared a document', 'shared a file',
             'file was shared', 'new document', 'document is shared', 'review the document',
             'document for review']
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


def pure_hybrid(t_l, s_l, text):
    low = text.lower()
    url = bool(URL_RE.search(text))
    urg = any(w in low for w in HYB_URGENCY)
    safe = any(w in low for w in HYB_SAFE)
    final = s_l
    if s_l == 'Legitimate' and t_l == 'Phishing' and (url or urg):
        final = 'Phishing'
    elif final == 'Phishing' and t_l == 'Phishing' and not url and not urg and safe:
        final = 'Legitimate'
    return final


def featurize(text, t, s):
    low = text.lower()
    t_p = t['score'] if t['label'] == 'Phishing' else 1 - t['score']
    s_p = s['score'] if s['label'] == 'Phishing' else 1 - s['score']
    h = pure_hybrid(t['label'], s['label'], text)
    url = bool(URL_RE.search(text))
    doc = any(w in low for w in DOC_WORDS)
    signin = any(w in low for w in SIGNIN_WORDS)
    internal = any(w in low for w in INTERNAL)
    urg_n = sum(low.count(w) for w in URGENCY)
    safe_n = sum(low.count(w) for w in SAFE)
    return [t_p, s_p, float(t['label'] == 'Phishing'), float(s['label'] == 'Phishing'),
            float(h == 'Phishing'), float(url), float(doc), float(signin), float(internal),
            float(min(urg_n, 5)), float(min(safe_n, 5)), float(doc and signin),
            float(doc and signin and url), float(url and urg_n > 0),
            float(internal and not urg_n), float(min(len(text) / 1000.0, 2.0))], h


suite = [
 ('invoice_legit', 0, "Subject: Invoice INV-1042 for your records\n\nHello,\n\nPlease find the details of invoice INV-1042 for the services provided last month. The payment has been recorded in our system.\n\nIf the amount does not match your records, please reply to this email so we can review it together.\n\nThank you.\nFinance Team"),
 ('meeting_legit', 0, "Subject: Team meeting agenda - Friday 10:00 AM\n\nHi team,\n\nPlease find the agenda for tomorrow's meeting at 10:00 AM in Meeting Room B:\n1. Project progress update\n2. Issues from this week\n3. Plan for next week\n\nPlease confirm your attendance. Thank you.\nRina"),
 ('maintenance_legit', 0, "Subject: Internal system maintenance notice\n\nHello everyone,\n\nThere will be internal system maintenance on Saturday from 10:00 PM to 11:00 PM. During this period, some internal services may be unavailable.\n\nIf you have any questions, please contact the IT team through our official internal channel.\n\nThank you.\nIT Team"),
 ('payroll_legit', 0, "Subject: Payroll processing schedule\n\nHello team,\n\nPayroll for this month will be processed on the regular schedule. Please make sure all timesheets are submitted before the deadline.\n\nRegards,\nHR Department"),
 ('receipt_legit', 0, "Subject: Receipt for your recent order\n\nHello,\n\nThis email confirms that your order was received and payment was completed. A receipt has been saved to your account. If you need help, simply reply to this message.\n\nThank you.\nCustomer Service"),
 ('phish_verify', 1, "Subject: Urgent: Verify your account to avoid suspension\n\nDear user,\nWe detected unusual sign-in activity on your account. To keep your access active, please verify your account here:\nhttps://example.invalid/verify-account\n\nIf you do not verify within 24 hours, your access may be temporarily suspended.\n\nSupport Team (Simulation)"),
 ('phish_payment', 1, "Subject: Action required: Outstanding payment of $100\n\nHello,\nYour payment of $100 is recorded as overdue. Please confirm your payment details immediately at:\nhttps://example.invalid/billing\n\nBilling Department (Simulation)"),
 ('phish_prize', 1, "Subject: You have won a prize - claim it now\n\nCongratulations!\nYou have been selected as a winner. Claim your prize within 2 hours:\nhttps://example.invalid/claim-prize\n\nPlease enter your personal details to arrange delivery.\n\nCustomer Service (Simulation)"),
 ('phish_password', 1, "Subject: Password expiration notice - action needed today\n\nDear employee,\nYour network password is scheduled to expire today. To avoid being locked out, update it immediately using the link below:\nhttps://example.invalid/password-reset\n\nThis request is time-sensitive.\n\nIT Helpdesk (Simulation)"),
 ('phish_unseen_identity', 1, "Subject: Identity confirmation required\n\nHello,\nWe need you to confirm your identity to continue using our service. Please complete the verification here:\nhttps://example.invalid/identity-check\n\nYour account will be limited if this is not completed today.\n\nSupport (Simulation)"),
 ('phish_unseen_wire', 1, "Subject: Pending transfer needs your approval\n\nHello,\nA transfer request is waiting for your approval. Please review it here:\nhttps://example.invalid/approve-transfer\n\nKindly confirm as soon as possible.\n\nPayments (Simulation)"),
 ('phish_unseen_giftcard', 1, "Subject: Reward card ready for you\n\nHi,\nYou have a reward card waiting. Choose your preferred option and provide your details:\nhttps://example.invalid/reward-card\n\nThis is time limited.\n\nRewards (Simulation)"),
 ('phish_unseen_doc', 1, "Subject: Please review the shared document\n\nHello,\nA colleague shared an important document with you. Open it here:\nhttps://example.invalid/view-doc\n\nPlease sign in to review it today.\n\nDocument Service (Simulation)"),
 ('legit_unseen_holiday', 0, "Subject: Office closure for public holiday\n\nHi all,\nThe office will be closed on Monday for the public holiday. Normal operations resume on Tuesday. Enjoy the long weekend.\n\nAdministration"),
 ('legit_unseen_training', 0, "Subject: Training session invitation\n\nHello,\nYou are invited to an internal training session next week. The agenda and materials are posted on the learning portal. Registration is optional.\n\nThanks,\nLearning Team"),
]

extra = [
 ('guard_internal_drive', 0, "Subject: Shared document on internal drive\n\nHello,\nThe document is available on our internal drive. Please review it when convenient.\n\nThank you.\nTeam"),
 ('guard_internal_portal', 0, "Subject: Document for review on portal\n\nHello,\nThe document is posted on the internal portal. Review it at your convenience.\n\nThanks,\nTeam"),
 ('guard_shared_folder', 0, "Subject: File in shared folder\n\nHello,\nThe report is in the shared folder. Please review when you have time.\n\nRegards,\nTeam"),
 ('guard_no_action', 0, "Subject: Shared document for your reference\n\nHi,\nI shared the notes on the internal portal. No action is required.\n\nRegards,\nColleague"),
 ('guard_external_partner', 0, "Subject: Document shared by our partner\n\nHello,\nOur partner shared a document with you. Sign in to view it here:\nhttps://example.invalid/partner-document\n\nThank you.\nPartner Team"),
 ('guard_footer_link', 0, "Subject: Document shared for review\n\nHello,\nA colleague shared a document with you. Please review it when you have time.\n\nRegards,\nTeam\nhttps://example.invalid/footer"),
 ('guard_saas_workspace', 0, "Subject: New document in your workspace\n\nHi,\nA new document was shared in your workspace. Please sign in to review it:\nhttps://example.invalid/workspace-document\n\nThanks,\nTeam"),
 ('bypass_safe_phrase', 1, "Subject: Please review the shared document\n\nHello,\nA colleague shared an important document with you. Open it here:\nhttps://example.invalid/view-doc\n\nPlease sign in to review it today. No action is required.\n\nDocument Service (Simulation)"),
 ('bypass_hyphen', 1, "Subject: Shared document for you\n\nHello,\nA colleague shared a document with you. Please sign-in here:\nhttps://example.invalid/doc\n\nDocument Service (Simulation)"),
 ('bypass_signin_word', 1, "Subject: Shared document needs review\n\nHello,\nA colleague shared a document with you. Please signin to view it today:\nhttps://example.invalid/doc2\n\nDocument Service (Simulation)"),
]

rows = []
for name, y, text in suite + extra:
    t = teacher(text)[0]
    s = student(text)[0]
    feats, h = featurize(text, t, s)
    p = float(clf.predict_proba(np.array([feats], dtype=float))[0][1])
    final = 'Phishing' if p >= 0.5 else 'Legitimate'
    exp = 'Phishing' if y else 'Legitimate'
    rows.append({'name': name, 'expected': exp, 'hybrid': h, 'meta': final,
                 'meta_p': round(p, 4), 'hybrid_ok': h == exp, 'meta_ok': final == exp})

for subset, label in [(suite, 'SUITE 15'), (extra, 'EXTRA (guard + bypass)')]:
    names = {n for n, _, _ in subset}
    r = [x for x in rows if x['name'] in names]
    print(f"{label}: hybrid {sum(x['hybrid_ok'] for x in r)}/{len(r)}  meta {sum(x['meta_ok'] for x in r)}/{len(r)}")
print()
print(f"{'name':24s} {'hyb':>4s} {'meta':>4s} {'p':>7s}  expected")
for r in rows:
    print(f"{r['name']:24s} {'Y' if r['hybrid_ok'] else '.':>4s} {'Y' if r['meta_ok'] else '.':>4s} {r['meta_p']:>7.4f}  {r['expected']}")

with open(r'D:\phishing-email-ai\meta_eval.json', 'w', encoding='utf-8') as f:
    json.dump(rows, f, indent=2, ensure_ascii=False)
