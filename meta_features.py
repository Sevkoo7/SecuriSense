import re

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


def featurize(text, t_scores, s_scores, hybrid):
    low = text.lower()
    t_p = float(t_scores['Phishing'])
    s_p = float(s_scores['Phishing'])
    url = bool(URL_RE.search(text))
    doc = any(w in low for w in DOC_WORDS)
    signin = any(w in low for w in SIGNIN_WORDS)
    internal = any(w in low for w in INTERNAL)
    urg_n = sum(low.count(w) for w in URGENCY)
    safe_n = sum(low.count(w) for w in SAFE)
    return [
        t_p, s_p,
        float(t_p >= 0.5), float(s_p >= 0.5), float(hybrid == 'Phishing'),
        float(url), float(doc), float(signin), float(internal),
        float(min(urg_n, 5)), float(min(safe_n, 5)),
        float(doc and signin), float(doc and signin and url),
        float(url and urg_n > 0), float(internal and not urg_n),
        float(min(len(text) / 1000.0, 2.0)),
    ]
