import os
os.environ['HF_HOME'] = r'D:\phishing-email-ai\hf-cache'
os.environ['HF_HUB_DISABLE_SYMLINKS_WARNING'] = '1'
from datasets import load_dataset

repos = [
    'puyang2025/seven-phishing-email-datasets',
    'darkknight25/phishing_benign_email_dataset',
    'Dizzzy0x00/LLMGen-Phishing-Email-Dataset',
    'drorrabin/phishing_emails-data',
]

for repo in repos:
    print('\n===', repo, '===')
    try:
        ds = load_dataset(repo, split='train', streaming=True)
        it = iter(ds)
        for i in range(2):
            row = next(it)
            print('KEYS', list(row.keys()))
            print({k: ascii(str(v))[:220] for k, v in row.items()})
    except Exception as e:
        print('ERR', repr(e)[:300])
