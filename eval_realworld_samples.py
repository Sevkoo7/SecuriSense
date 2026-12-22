import os, json, re
os.environ['HF_HOME'] = r'D:\phishing-email-ai\hf-cache'
os.environ['HUGGINGFACE_HUB_CACHE'] = r'D:\phishing-email-ai\hf-cache'
os.environ['HF_HUB_DISABLE_SYMLINKS_WARNING'] = '1'

import numpy as np
import joblib
from transformers import pipeline
from meta_features import featurize as meta_featurize

TEACHER = 'Auguzcht/securisense-phishing-detection'
STUDENT = r'D:\phishing-email-ai\trained-securisense-finetuned'
CACHE = r'D:\phishing-email-ai\hf-cache'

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
    return {d['label']: float(d['score']) for d in out}

print('Loading models...')
teacher = pipeline('text-classification', model=TEACHER, tokenizer=TEACHER,
                   cache_dir=CACHE, truncation=True, max_length=256, device=-1, top_k=None)
student = pipeline('text-classification', model=STUDENT, tokenizer=STUDENT,
                   truncation=True, max_length=256, device=-1, top_k=None)
meta = joblib.load(r'D:\phishing-email-ai\meta_model.joblib')['model']

# Safe simulations INSPIRED by real-world reported phishing patterns.
# All links/domains are example.invalid. No real credentials, no real malicious payloads.
samples = [
    ("rw_qr_mfa_reauth", 1,
     "Subject: Action required: Your Microsoft Authenticator will expire today\n\n"
     "Hello,\n\n"
     "Our records show your multi-factor authentication for Microsoft 365 will expire today. "
     "To keep access to your account, please scan the QR code in the attached image to re-authenticate your device.\n\n"
     "If you do not complete this today, access to email and Teams may be interrupted.\n\n"
     "IT Support\nMicrosoft 365 Security (Simulation)"),

    ("rw_hr_bonus_qr", 1,
     "Subject: HR Notice: Enhanced Bonus Distribution - Action Needed\n\n"
     "Dear Employee,\n\n"
     "Your attention is requested for the updated bonus distribution document prepared by HR/Payroll. "
     "Please scan the QR code in the attached file with your phone to securely review the document.\n\n"
     "Do not share this email as it contains a secure link to your personal record.\n\n"
     "Human Resources Department (Simulation)"),

    ("rw_voicemail_listen", 1,
     "Subject: New Voicemail Message (0:59) for you\n\n"
     "You received a new voicemail message.\n\n"
     "From: External Caller\nDuration: 0:59\nDate: Today\n\n"
     "Listen to your message here:\nhttps://example.invalid/voicemail/listen\n\n"
     "If you were not expecting this message, please sign in to verify your mailbox.\n\n"
     "Voicemail Service (Simulation)"),

    ("rw_docusign_benefits", 1,
     "Subject: Action Required: Review Updated Compensation & Benefits Policy\n\n"
     "Hello,\n\n"
     "Your updated compensation and benefits agreement is ready for review. "
     "Please review and sign the document to confirm your 2026 enrollment:\n"
     "https://example.invalid/docusign/review\n\n"
     "This must be completed within 24 hours to avoid delays to payroll.\n\n"
     "HR Benefits Team (Simulation)"),

    ("rw_onedrive_invoice", 1,
     "Subject: Purchase Order PO-74982 - Invoice Shared via OneDrive\n\n"
     "Hello,\n\n"
     "A file was shared with you: Invoice_PO-74982.pdf\n\n"
     "View in OneDrive:\nhttps://example.invalid/onedrive/invoice-po74982\n\n"
     "Please review the invoice and confirm payment status.\n\n"
     "Accounts Payable (Simulation)"),

    ("rw_shipping_reschedule", 1,
     "Subject: Delivery failed - reschedule required\n\n"
     "Dear Customer,\n\n"
     "We were unable to deliver your package today because an address confirmation is needed. "
     "Please confirm your delivery details and pay the small redelivery fee within 24 hours:\n"
     "https://example.invalid/delivery/reschedule\n\n"
     "If no action is taken, the package will be returned to sender.\n\n"
     "Delivery Support (Simulation)"),

    ("rw_bank_detail_change", 1,
     "Subject: URGENT: Updated bank details for outstanding invoice\n\n"
     "Dear Accounts Payable,\n\n"
     "Please note our bank account details have recently changed due to an internal audit. "
     "For the attached outstanding invoice, kindly remit today's payment to the new account listed below and confirm once sent.\n\n"
     "New beneficiary details are provided in the attached remittance form. Treat this as urgent to avoid service interruption.\n\n"
     "Regards,\nBilling Department (Simulation)"),

    ("rw_fax_secure", 1,
     "Subject: You have received a secure fax (3 pages)\n\n"
     "Hello,\n\n"
     "A secure fax document is waiting for you.\n\n"
     "Reference: FX-2026-1042\nPages: 3\n\n"
     "Open secure fax:\nhttps://example.invalid/securefax/view\n\n"
     "For your security, this message will expire soon.\n\n"
     "Secure Fax Service (Simulation)"),

    ("rw_legit_password_reset_confirm", 0,
     "Subject: Your password was changed\n\n"
     "Hi,\n\n"
     "This is a confirmation that the password for your account was changed successfully. "
     "If you made this change, no further action is required.\n\n"
     "If you did not make this change, please contact support through the official help page in your account.\n\n"
     "Thanks,\nAccount Security Team"),

    ("rw_legit_newsletter", 0,
     "Subject: This month in engineering: updates and tips\n\n"
     "Hello,\n\n"
     "Here are this month's engineering updates, new blog posts, and tips from the team. "
     "You can read the full newsletter on our website at your convenience.\n\n"
     "You are receiving this because you subscribed to product updates. "
     "If you no longer wish to receive these emails, you can manage your preferences in your account settings.\n\n"
     "Best regards,\nProduct Team"),
]

rows = []
for name, y, text in samples:
    t_out = scores_from_pipe(teacher(text)[0])
    s_out = scores_from_pipe(student(text)[0])
    t_label = max(t_out, key=t_out.get)
    s_label = max(s_out, key=s_out.get)
    hybrid = pure_hybrid(t_label, s_label, text)
    feats = np.array([meta_featurize(text, t_out, s_out, hybrid)], dtype=float)
    p = float(meta.predict_proba(feats)[0][1])
    meta_label = 'Phishing' if p >= 0.5 else 'Legitimate'
    exp = 'Phishing' if y else 'Legitimate'
    rows.append({
        'name': name, 'expected': exp,
        'teacher': t_label, 'student': s_label,
        'hybrid': hybrid, 'meta': meta_label,
        'meta_p': round(p, 4),
        'hybrid_ok': hybrid == exp, 'meta_ok': meta_label == exp,
    })

print()
print(f"HYBRID: {sum(r['hybrid_ok'] for r in rows)}/{len(rows)}  META_LAMA: {sum(r['meta_ok'] for r in rows)}/{len(rows)}")
print()
print(f"{'name':34s} {'exp':9s} {'teacher':10s} {'student':10s} {'hybrid':10s} {'meta':10s} {'p':>7s}  H M")
for r in rows:
    hm = ('Y' if r['hybrid_ok'] else '.') + ' ' + ('Y' if r['meta_ok'] else '.')
    print(f"{r['name']:34s} {r['expected']:9s} {r['teacher']:10s} {r['student']:10s} {r['hybrid']:10s} {r['meta']:10s} {r['meta_p']:>7.4f}  {hm}")

with open(r'D:\phishing-email-ai\realworld_eval.json', 'w', encoding='utf-8') as f:
    json.dump(rows, f, indent=2, ensure_ascii=False)
print('\nSAVED D:\\phishing-email-ai\\realworld_eval.json')
