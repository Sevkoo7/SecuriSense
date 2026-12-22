import json
import os
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

TEACHER_ID = 'Auguzcht/securisense-phishing-detection'
STUDENT_PATH = r'D:\phishing-email-ai\trained-securisense-finetuned'
CACHE = r'D:\phishing-email-ai\hf-cache'
os.environ['HF_HOME'] = CACHE
os.environ['HUGGINGFACE_HUB_CACHE'] = CACHE
os.environ['HF_HUB_DISABLE_SYMLINKS_WARNING'] = '1'

print('Loading teacher + student models...')
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
import re

teacher_tokenizer = AutoTokenizer.from_pretrained(TEACHER_ID, cache_dir=CACHE, local_files_only=True)
teacher_model = AutoModelForSequenceClassification.from_pretrained(TEACHER_ID, cache_dir=CACHE, local_files_only=True)
student_tokenizer = AutoTokenizer.from_pretrained(STUDENT_PATH, local_files_only=True)
student_model = AutoModelForSequenceClassification.from_pretrained(STUDENT_PATH, local_files_only=True)
teacher_model.eval()
student_model.eval()
print('Models ready (hybrid).')

URL_RE = re.compile(r'https?://|www\.|example\.invalid', re.I)
URGENCY = ['urgent', 'immediately', 'within 24 hours', 'action required', 'verify',
           'confirm your', 'expire', 'suspend', 'limited', 'claim', 'password',
           'sign in', 'login', 'time-sensitive', 'as soon as possible', 'respond within', 'today only', 'deadline']
SAFE = ['for your records', 'receipt', 'no action is required', 'no further payment',
        'has been recorded', 'has been completed', 'please reply', 'simply reply',
        'thank you', 'regards']

def _scores(model, tok, text: str):
    inputs = tok(text, return_tensors='pt', truncation=True, max_length=512)
    with torch.no_grad():
        logits = model(**inputs).logits
        probs = torch.softmax(logits, dim=-1)[0].tolist()
    labels = model.config.id2label
    return {labels[i]: float(probs[i]) for i in range(len(probs))}

def _signals(text: str):
    low = text.lower()
    return {
        'url': bool(URL_RE.search(text)),
        'urgency': any(w in low for w in URGENCY),
        'safe': any(w in low for w in SAFE),
    }

def predict(text: str):
    t_scores = _scores(teacher_model, teacher_tokenizer, text)
    s_scores = _scores(student_model, student_tokenizer, text)
    t_label = max(t_scores, key=t_scores.get)
    s_label = max(s_scores, key=s_scores.get)
    sig = _signals(text)

    final = s_label
    rule = 'student'
    if s_label == 'Legitimate' and t_label == 'Phishing' and (sig['url'] or sig['urgency']):
        final = 'Phishing'
        rule = 'teacher override (URL/urgensi)'
    elif final == 'Phishing' and t_label == 'Phishing' and not sig['url'] and not sig['urgency'] and sig['safe']:
        final = 'Legitimate'
        rule = 'safe-words override'

    if final == s_label:
        scores, conf = s_scores, s_scores[final]
    elif final == t_label:
        scores, conf = t_scores, t_scores[final]
    else:
        scores, conf = {'Phishing': 0.5, 'Legitimate': 0.5}, 0.5

    return {
        'label': final,
        'confidence': round(conf, 6),
        'scores': {l: round(s, 6) for l, s in scores.items()},
        'engine': 'hybrid (teacher + fine-tuned student)',
        'rule': rule,
        'teacher_label': t_label,
        'teacher_confidence': round(t_scores[t_label], 6),
        'student_label': s_label,
        'student_confidence': round(s_scores[s_label], 6),
        'signals': sig,
    }

HTML = r'''<!doctype html>
<html lang="id">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Dashboard Deteksi Email Phishing</title>
  <style>
    :root { --bg:#f6f8fb; --card:#ffffff; --text:#1f2937; --muted:#6b7280; --line:#e5e7eb; --accent:#2563eb; --danger:#dc2626; --safe:#16a34a; --danger-bg:#fef2f2; --safe-bg:#f0fdf4; }
    * { box-sizing: border-box; }
    body { margin:0; font-family: system-ui, -apple-system, Segoe UI, Roboto, Arial, sans-serif; background:var(--bg); color:var(--text); }
    .wrap { max-width: 1100px; margin: 28px auto; padding: 0 16px; }
    h1 { margin: 0 0 6px; font-size: 28px; }
    .sub { color:var(--muted); margin-bottom: 20px; }
    .grid { display:grid; grid-template-columns: 1.2fr 0.8fr; gap: 16px; }
    @media (max-width: 900px) { .grid { grid-template-columns: 1fr; } }
    .card { background:var(--card); border:1px solid var(--line); border-radius: 12px; padding: 18px; box-shadow: 0 1px 2px rgba(0,0,0,.04); }
    .card h2 { margin:0 0 12px; font-size: 16px; }
    textarea { width:100%; min-height: 220px; resize: vertical; padding: 12px; border:1px solid #d1d5db; border-radius: 8px; font: 14px/1.5 ui-monospace, SFMono-Regular, Consolas, monospace; }
    textarea:focus { outline: 2px solid #bfdbfe; border-color: var(--accent); }
    .row { display:flex; gap:10px; align-items:center; margin-top: 12px; flex-wrap: wrap; }
    button { background:var(--accent); color:white; border:none; padding: 10px 16px; border-radius: 8px; font-weight: 600; cursor:pointer; }
    button:hover { filter: brightness(0.95); }
    button.secondary { background:#eef2ff; color:#3730a3; }
    .muted { color:var(--muted); font-size: 13px; }
    .result { margin-top: 14px; padding: 16px; border-radius: 10px; border:1px solid var(--line); background:#fafafa; min-height: 120px; }
    .badge { display:inline-block; padding: 6px 12px; border-radius: 999px; font-weight: 700; font-size: 14px; }
    .badge.phishing { background:var(--danger-bg); color:var(--danger); border:1px solid #fecaca; }
    .badge.legitimate { background:var(--safe-bg); color:var(--safe); border:1px solid #bbf7d0; }
    .score-bar { margin-top: 12px; }
    .bar-label { display:flex; justify-content:space-between; font-size: 13px; margin-bottom: 4px; }
    .bar-track { height: 10px; background:#e5e7eb; border-radius: 999px; overflow:hidden; }
    .bar-fill { height: 100%; border-radius: 999px; transition: width .2s ease; }
    .bar-fill.phishing { background: var(--danger); }
    .bar-fill.legitimate { background: var(--safe); }
    .meta { margin-top: 10px; font-size: 13px; color: var(--muted); }
    .samples button { font-size: 12px; padding: 6px 10px; }
    table { width:100%; border-collapse: collapse; font-size: 13px; }
    th, td { padding: 10px 8px; border-bottom: 1px solid var(--line); text-align:left; vertical-align: top; }
    th { color: var(--muted); font-weight: 600; }
    .pill { padding: 2px 8px; border-radius: 999px; font-size: 12px; font-weight: 600; }
    .pill.p { background: #fee2e2; color: #b91c1c; }
    .pill.l { background: #dcfce7; color: #15803d; }
    .empty { color: var(--muted); padding: 18px 0; text-align:center; }
    .footer { margin-top: 16px; font-size: 12px; color: var(--muted); }
    .err { color: #b91c1c; background:#fef2f2; padding:10px; border-radius:8px; border:1px solid #fecaca; }
  </style>
</head>
<body>
  <div class="wrap">
    <h1>Dashboard Deteksi Email Phishing</h1>
    <div class="sub">Engine: <b>Hybrid</b> &middot; Teacher: <b>SecuriSense (asli)</b> + Student: <b>SecuriSense fine-tune anti-forgetting</b> &middot; Klasifikasi: Phishing / Legitimate</div>

    <div class="grid">
      <div class="card">
        <h2>Masukkan teks email</h2>
        <textarea id="emailText" placeholder="Paste subject / isi email di sini..."></textarea>
        <div class="row samples">
          <span class="muted">Contoh:</span>
          <button class="secondary" onclick="useSample('phish')">Contoh phishing</button>
          <button class="secondary" onclick="useSample('legit')">Contoh legitimate</button>
          <button class="secondary" onclick="clearText()">Bersihkan</button>
        </div>
        <div class="row">
          <button id="btnAnalyze" onclick="analyze()">Analisis Email</button>
          <span id="status" class="muted"></span>
        </div>
        <div id="result" class="result">
          <span class="muted">Hasil analisis akan muncul di sini.</span>
        </div>
      </div>

      <div class="card">
        <h2>Ringkasan</h2>
        <div id="summary">
          <div class="meta">Total analisis: <b id="totalCount">0</b></div>
          <div class="meta">Phishing: <b id="phishCount" style="color:var(--danger)">0</b></div>
          <div class="meta">Legitimate: <b id="legitCount" style="color:var(--safe)">0</b></div>
        </div>
        <div style="margin-top:16px">
          <div class="meta" style="margin-bottom:6px;">Confidence terakhir</div>
          <div class="bar-track"><div id="lastBar" class="bar-fill legitimate" style="width:0%"></div></div>
          <div class="meta" id="lastBarLabel">-</div>
        </div>
        <div class="footer">
          Catatan: model ini alat bantu berbasis teks (English). Gunakan bersama filter keamanan lain.
        </div>
      </div>
    </div>

    <div class="card" style="margin-top:16px;">
      <h2>Riwayat analisis (sesi ini)</h2>
      <div style="overflow:auto;">
        <table>
          <thead><tr><th>Waktu</th><th>Label</th><th>Confidence</th><th>Cuplikan teks</th></tr></thead>
          <tbody id="historyBody"><tr><td colspan="4" class="empty">Belum ada analisis.</td></tr></tbody>
        </table>
      </div>
    </div>
  </div>

<script>
const history = [];
const samples = {
  phish: "Subject: Urgent! Your account will be suspended\\n\\nDear user, we detected unusual sign-in activity on your account. Your password expires today. Click the link below to verify your account immediately or your access will be permanently disabled:\\nhttp://microsoft-security-reset.example.co/login\\n\\nMicrosoft Security Team",
  legit: "Subject: Team meeting agenda - Friday 10:00 AM\\n\\nHi team,\\n\\nAttached is the agenda for tomorrow's meeting at 10:00 AM in Meeting Room B. Please review the action items and let me know if you have any comments before we start.\\n\\nThanks,\\nRina"
};

function useSample(kind) {
  document.getElementById('emailText').value = samples[kind] || '';
}
function clearText() {
  document.getElementById('emailText').value = '';
  document.getElementById('result').innerHTML = '<span class="muted">Hasil analisis akan muncul di sini.</span>';
}

function esc(s) {
  return String(s).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
}

async function analyze() {
  const text = document.getElementById('emailText').value.trim();
  const status = document.getElementById('status');
  const btn = document.getElementById('btnAnalyze');
  const resultEl = document.getElementById('result');
  if (!text) { resultEl.innerHTML = '<div class="err">Masukkan teks email terlebih dahulu.</div>'; return; }
  btn.disabled = true;
  status.textContent = 'Menganalisis...';
  resultEl.innerHTML = '<span class="muted">Memproses...</span>';
  try {
    const resp = await fetch('/predict', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({text})
    });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.error || 'Request gagal');
    renderResult(data);
    addHistory(text, data);
  } catch (e) {
    resultEl.innerHTML = '<div class="err">Error: ' + esc(e.message) + '</div>';
  } finally {
    btn.disabled = false;
    status.textContent = '';
  }
}

function renderResult(data) {
  const label = data.label || 'Unknown';
  const conf = Number(data.confidence || 0);
  const isPhish = label.toLowerCase() === 'phishing';
  const pct = (conf * 100).toFixed(2);
  const scores = data.scores || {};
  const phishScore = Number(scores.Phishing ?? (isPhish ? conf : 1-conf));
  const legitScore = Number(scores.Legitimate ?? (isPhish ? 1-conf : conf));

  document.getElementById('result').innerHTML = `
    <div style="display:flex; align-items:center; gap:12px; flex-wrap:wrap;">
      <span class="badge ${isPhish ? 'phishing' : 'legitimate'}">${isPhish ? 'PHISHING' : 'LEGITIMATE'}</span>
      <span style="font-size:14px; color:var(--muted);">Confidence: <b style="color:var(--text)">${pct}%</b></span>
    </div>
    <div class="score-bar">
      <div class="bar-label"><span>Phishing</span><span>${(phishScore*100).toFixed(2)}%</span></div>
      <div class="bar-track"><div class="bar-fill phishing" style="width:${(phishScore*100).toFixed(2)}%"></div></div>
    </div>
    <div class="score-bar">
      <div class="bar-label"><span>Legitimate</span><span>${(legitScore*100).toFixed(2)}%</span></div>
      <div class="bar-track"><div class="bar-fill legitimate" style="width:${(legitScore*100).toFixed(2)}%"></div></div>
    </div>
    <div class="meta">Keputusan: <b>${isPhish ? 'Email terindikasi phishing. Jangan klik link / jangan berikan kredensial.' : 'Email terindikasi legitimate. Tetap verifikasi pengirim jika ragu.'}</b></div>
    <div class="meta">Engine: <b>${esc(data.engine || 'hybrid')}</b> &middot; Teacher: <b>${esc(data.teacher_label || '-')}</b> &middot; Student: <b>${esc(data.student_label || '-')}</b> &middot; Aturan: <b>${esc(data.rule || '-')}</b></div>
  `;

  const lastBar = document.getElementById('lastBar');
  lastBar.style.width = pct + '%';
  lastBar.className = 'bar-fill ' + (isPhish ? 'phishing' : 'legitimate');
  document.getElementById('lastBarLabel').textContent = label + ' (' + pct + '%)';
}

function addHistory(text, data) {
  const item = {
    time: new Date().toLocaleTimeString('id-ID'),
    label: data.label,
    confidence: data.confidence,
    text: text.replace(/\s+/g, ' ').slice(0, 90) + (text.length > 90 ? '...' : '')
  };
  history.unshift(item);
  const phish = history.filter(h => (h.label||'').toLowerCase() === 'phishing').length;
  const legit = history.length - phish;
  document.getElementById('totalCount').textContent = history.length;
  document.getElementById('phishCount').textContent = phish;
  document.getElementById('legitCount').textContent = legit;

  const body = document.getElementById('historyBody');
  body.innerHTML = history.map(h => {
    const isPhish = (h.label||'').toLowerCase() === 'phishing';
    return `<tr>
      <td>${esc(h.time)}</td>
      <td><span class="pill ${isPhish ? 'p':'l'}">${esc(h.label)}</span></td>
      <td>${(Number(h.confidence)*100).toFixed(2)}%</td>
      <td>${esc(h.text)}</td>
    </tr>`;
  }).join('');
}
</script>
</body>
</html>'''

class Handler(BaseHTTPRequestHandler):
    def _send(self, status, content_type, body: bytes):
        self.send_response(status)
        self.send_header('Content-Type', content_type)
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Access-Control-Allow-Origin', '*')
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if urlparse(self.path).path in ('/', '/index.html'):
            self._send(200, 'text/html; charset=utf-8', HTML.encode('utf-8'))
        elif urlparse(self.path).path == '/health':
            self._send(200, 'application/json', json.dumps({'ok': True, 'engine': 'hybrid',
                'teacher': TEACHER_ID, 'student': STUDENT_PATH}).encode('utf-8'))
        else:
            self._send(404, 'text/plain; charset=utf-8', b'Not found')

    def do_OPTIONS(self):
        self.send_response(204)
        self.send_header('Access-Control-Allow-Origin', '*')
        self.send_header('Access-Control-Allow-Methods', 'POST, GET, OPTIONS')
        self.send_header('Access-Control-Allow-Headers', 'Content-Type')
        self.end_headers()

    def do_POST(self):
        if urlparse(self.path).path != '/predict':
            self._send(404, 'application/json', json.dumps({'error': 'Not found'}).encode('utf-8'))
            return
        try:
            length = int(self.headers.get('Content-Length', 0))
            raw = self.rfile.read(length)
            payload = json.loads(raw.decode('utf-8') or '{}')
            text = (payload.get('text') or '').strip()
            if not text:
                self._send(400, 'application/json', json.dumps({'error': 'Field "text" is required'}).encode('utf-8'))
                return
            result = predict(text)
            self._send(200, 'application/json', json.dumps(result).encode('utf-8'))
        except Exception as e:
            self._send(500, 'application/json', json.dumps({'error': str(e)}).encode('utf-8'))

    def log_message(self, format, *args):
        # quieter console
        print('%s - %s' % (self.address_string(), format % args))

if __name__ == '__main__':
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 7860
    server = ThreadingHTTPServer(('127.0.0.1', port), Handler)
    print(f'Dashboard running at http://127.0.0.1:{port}')
    print('Press Ctrl+C to stop.')
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        print('Stopped.')
