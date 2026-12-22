"""Update hardcoded D:\\phishing-email-ai paths in launcher scripts to this repo's root."""
from pathlib import Path

OLD = r'D:\phishing-email-ai'
ROOT = str(Path(__file__).resolve().parent)
TARGETS = ['dashboard.py', 'detect_phishing.py', 'start_dashboard.bat', 'detect_phishing.bat']

if ROOT == OLD:
    print('Already using default root:', OLD)
else:
    for name in TARGETS:
        p = Path(ROOT) / name
        if not p.exists():
            continue
        txt = p.read_text(encoding='utf-8', errors='replace')
        new = txt.replace(OLD, ROOT)
        if new != txt:
            p.write_text(new, encoding='utf-8')
            print('Updated', name)
    print('Project root set to:', ROOT)
