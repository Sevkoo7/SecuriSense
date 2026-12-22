from transformers import pipeline
import json

MODEL = r'D:\phishing-email-ai\trained-model-diff-dataset'
clf = pipeline('text-classification', model=MODEL, tokenizer=MODEL, truncation=True, max_length=256)

samples = {
    'invoice_legit': "Subject: Invoice INV-1042 for your records\n\nHello,\n\nPlease find the details of invoice INV-1042 for the services provided last month. The payment has been recorded in our system.\n\nIf the amount does not match your records, please reply to this email so we can review it together.\n\nThank you.\nFinance Team",
    'phish_verify': "Subject: Urgent: Verify your account to avoid suspension\n\nDear user,\nWe detected unusual sign-in activity on your account. To keep your access active, please verify your account here:\nhttps://example.invalid/verify-account\n\nIf you do not verify within 24 hours, your access may be temporarily suspended.\n\nSupport Team (Simulation)",
    'phish_invoice': "Subject: Action required: Outstanding payment of $100\n\nHello,\nYour payment of $100 is recorded as overdue. Please confirm your payment details immediately at:\nhttps://example.invalid/billing\n\nIgnore this message if you have already paid.\n\nBilling Department (Simulation)",
    'phish_prize': "Subject: You have won a prize - claim it now\n\nCongratulations!\nYou have been selected as a winner. Claim within 2 hours:\nhttps://example.invalid/claim-prize\n\nEnter your personal details to arrange delivery.\n\nCustomer Service (Simulation)",
    'meeting_legit': "Subject: Team meeting agenda - Friday 10:00 AM\n\nHi team,\nPlease find the agenda for tomorrow's meeting at 10:00 AM in Meeting Room B.\nPlease confirm your attendance. Thank you.\nRina",
    'maintenance_legit': "Subject: Internal system maintenance notice\n\nHello everyone,\nThere will be internal system maintenance on Saturday from 10:00 PM to 11:00 PM.\nIf you have any questions, please contact the IT team through our official internal channel.\n\nThank you.\nIT Team",
}

for name, text in samples.items():
    r = clf(text)[0]
    print(json.dumps({'name': name, 'label': r['label'], 'score': round(r['score'], 4)}, ensure_ascii=False))
