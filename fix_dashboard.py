from pathlib import Path

p = Path(r'D:\phishing-email-ai\dashboard.py')
s = p.read_text(encoding='utf-8')

old1 = """  document.getElementById('result').innerHTML = \n    <div style=\"display:flex; align-items:center; gap:12px; flex-wrap:wrap;\">\n      <span class=\"badge \"></span>\n      <span style=\"font-size:14px; color:var(--muted);\">Confidence: <b style=\"color:var(--text)\">%</b></span>\n    </div>\n    <div class=\"score-bar\">\n      <div class=\"bar-label\"><span>Phishing</span><span>%</span></div>\n      <div class=\"bar-track\"><div class=\"bar-fill phishing\" style=\"width:%\"></div></div>\n    </div>\n    <div class=\"score-bar\">\n      <div class=\"bar-label\"><span>Legitimate</span><span>%</span></div>\n      <div class=\"bar-track\"><div class=\"bar-fill legitimate\" style=\"width:%\"></div></div>\n    </div>\n    <div class=\"meta\">Keputusan: <b></b></div>\n  ;"""

new1 = r"""  document.getElementById('result').innerHTML = `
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
  `;"""

assert old1 in s, "old1 not found"
s = s.replace(old1, new1)

old2 = """  body.innerHTML = history.map(h => {\n    const isPhish = (h.label||'').toLowerCase() === 'phishing';\n    return <tr>\n      <td></td>\n      <td><span class=\"pill \"></span></td>\n      <td>%</td>\n      <td></td>\n    </tr>;\n  }).join('');"""

new2 = r"""  body.innerHTML = history.map(h => {
    const isPhish = (h.label||'').toLowerCase() === 'phishing';
    return `<tr>
      <td>${esc(h.time)}</td>
      <td><span class="pill ${isPhish ? 'p':'l'}">${esc(h.label)}</span></td>
      <td>${(Number(h.confidence)*100).toFixed(2)}%</td>
      <td>${esc(h.text)}</td>
    </tr>`;
  }).join('');"""

assert old2 in s, "old2 not found"
s = s.replace(old2, new2)

p.write_text(s, encoding='utf-8')
print('fixed')
