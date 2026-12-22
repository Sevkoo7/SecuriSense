import os, re, json
os.environ['HF_HOME'] = r'D:\phishing-email-ai\hf-cache'
os.environ['HUGGINGFACE_HUB_CACHE'] = r'D:\phishing-email-ai\hf-cache'

from transformers import pipeline

TEACHER = 'Auguzcht/securisense-phishing-detection'
V1 = r'D:\phishing-email-ai\trained-securisense-finetuned'
CACHE = r'D:\phishing-email-ai\hf-cache'

teacher = pipeline('text-classification', model=TEACHER, tokenizer=TEACHER,
                   cache_dir=CACHE, truncation=True, max_length=256, device=-1)
v1 = pipeline('text-classification', model=V1, tokenizer=V1,
              truncation=True, max_length=256, device=-1)

URL_RE = re.compile(r'https?://|www\.|example\.invalid', re.I)
URGENCY = ['urgent', 'immediately', 'within 24 hours', 'action required', 'verify',
           'confirm your', 'expire', 'suspend', 'limited', 'claim', 'password',
           'sign in', 'login', 'time-sensitive', 'as soon as possible', 'respond within', 'today only', 'deadline']
SAFE = ['for your records', 'receipt', 'no action is required', 'no further payment',
        'has been recorded', 'has been completed', 'please reply', 'simply reply',
        'thank you', 'regards']

DOC = ['shared document', 'document was shared', 'shared a document', 'shared a file',
       'file was shared', 'new document', 'document is shared', 'review the document']
SIGNIN = ['sign in', 'log in', 'open it here', 'view it', 'access it', 'review it']
INTERNAL_SAFE = ['internal portal', 'internal drive', 'internal workspace', 'shared drive',
                 'shared folder', 'at your convenience', 'when convenient',
                 'no action is required', 'no action needed']


def signals(text):
    low = text.lower()
    return bool(URL_RE.search(text)), any(w in low for w in URGENCY), any(w in low for w in SAFE)


def hybrid(t, s, text):
    url, urg, safe = signals(text)
    final = s
    if s == 'Legitimate' and t == 'Phishing' and (url or urg):
        final = 'Phishing'
    elif final == 'Phishing' and t == 'Phishing' and not url and not urg and safe:
        final = 'Legitimate'
    return final


def special_rule(final, text):
    """Only fires when BOTH models said Legitimate. Returns (label, fired)."""
    if final != 'Legitimate':
        return final, False
    low = text.lower()
    has_url = bool(URL_RE.search(text))
    has_doc = any(w in low for w in DOC)
    has_signin = any(w in low for w in SIGNIN)
    is_internal = any(w in low for w in INTERNAL_SAFE)
    if has_url and has_doc and has_signin and not is_internal:
        return 'Phishing', True
    return final, False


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

# Extra legitimate "document" emails to measure false positives of the new rule
guard = [
 ('guard_internal_drive', 0, "Subject: Shared document on internal drive\n\nHello,\nThe document is available on our internal drive. Please review it when convenient.\n\nThank you.\nTeam"),
 ('guard_internal_portal', 0, "Subject: Document for review on portal\n\nHello,\nThe document is posted on the internal portal. Review it at your convenience.\n\nThanks,\nTeam"),
 ('guard_shared_folder', 0, "Subject: File in shared folder\n\nHello,\nThe report is in the shared folder. Please review when you have time.\n\nRegards,\nTeam"),
 ('guard_no_action', 0, "Subject: Shared document for your reference\n\nHi,\nI shared the notes on the internal portal. No action is required.\n\nRegards,\nColleague"),
]

rows = []
for name, y, text in suite + guard:
    exp = 'Phishing' if y else 'Legitimate'
    t = teacher(text)[0]['label']
    s = v1(text)[0]['label']
    base = hybrid(t, s, text)
    final, fired = special_rule(base, text)
    rows.append({'name': name, 'expected': exp, 'teacher': t, 'student': s,
                 'hybrid': base, 'with_rule': final, 'rule_fired': fired,
                 'correct_base': base == exp, 'correct_rule': final == exp})

base_ok = sum(r['correct_base'] for r in rows)
rule_ok = sum(r['correct_rule'] for r in rows)
fired = [r['name'] for r in rows if r['rule_fired']]
print(f'base hybrid : {base_ok}/{len(rows)}')
print(f'with rule   : {rule_ok}/{len(rows)}')
print('rule fired on:', fired)
print()
print(f"{'name':24s} {'base':>5s} {'rule':>5s} {'fire':>5s}  expected")
for r in rows:
    m = lambda k: 'Y' if r[k] else '.'
    print(f"{r['name']:24s} {m('correct_base'):>5s} {m('correct_rule'):>5s} {m('rule_fired'):>5s}  {r['expected']}")

with open(r'D:\phishing-email-ai\special_rule_eval.json', 'w', encoding='utf-8') as f:
    json.dump(rows, f, indent=2, ensure_ascii=False)
