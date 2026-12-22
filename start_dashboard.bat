@echo off
setlocal
cd /d "D:\phishing-email-ai"

REM Jika dashboard sudah berjalan, langsung buka browser
powershell -NoProfile -Command "try { $r = Invoke-WebRequest -UseBasicParsing 'http://127.0.0.1:7860/health' -TimeoutSec 2; if ($r.StatusCode -eq 200) { exit 0 } else { exit 1 } } catch { exit 1 }" >nul 2>&1
if %errorlevel%==0 (
    echo Dashboard sudah berjalan.
    start "" "http://127.0.0.1:7860"
    exit /b 0
)

echo Menjalankan dashboard phishing-email-ai...
start "Phishing Dashboard" "D:\phishing-email-ai\.venv\Scripts\python.exe" "D:\phishing-email-ai\dashboard.py" 7860

echo Menunggu model dimuat (bisa 20-40 detik)...
powershell -NoProfile -Command "$ok=$false; for($i=0;$i -lt 90;$i++){ try { $r=Invoke-WebRequest -UseBasicParsing 'http://127.0.0.1:7860/health' -TimeoutSec 2; if($r.StatusCode -eq 200){ $ok=$true; break } } catch {}; Start-Sleep -Seconds 2 }; if($ok){ Write-Host 'Dashboard siap.' } else { Write-Host 'Dashboard belum merespons. Periksa jendela Phishing Dashboard.' }"

start "" "http://127.0.0.1:7860"
exit /b 0
