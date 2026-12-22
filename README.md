# Phishing Email AI

Detektor email phishing berbasis teks yang berjalan lokal. Menggunakan **dua model AI** (BERT) + aturan koreksi hybrid:

| Komponen | Model / File | Peran |
|---|---|---|
| Teacher (AI #1) | `Auguzcht/securisense-phishing-detection` (cache: `hf-cache/models--Auguzcht--securisense-phishing-detection`) | Deteksi phishing umum |
| Student (AI #2) | `trained-securisense-finetuned` | Fine-tune anti-forgetting (replay + LwF distillation) |
| Aturan hybrid | `dashboard.py` | Koreksi memakai sinyal URL, urgensi, dan kata aman (bukan AI) |

**Status aktif:** dashboard memakai *hybrid murni* (teacher + student + aturan sinyal). Meta-model (`meta_model.joblib`, `meta_model_dataset.joblib`) hanya artefak eksperimen dan **tidak terpasang**.

## Struktur utama

- `dashboard.py` / `start_dashboard.bat` — dashboard web lokal (`http://127.0.0.1:7860`, tombol **Analisis Email**, endpoint `GET /health` dan `POST /predict`).
- `detect_phishing.py` / `detect_phishing.bat` — CLI deteksi.
- `meta_features.py`, `meta_model.joblib`, `meta_model_dataset.joblib` — eksperimen meta-classifier.
- `train_*.py`, `eval_*.py`, `test_*.py`, `fix_dashboard.py`, `download_and_test.py`, `inspect_datasets.py` — skrip training & evaluasi.
- `*_report.json`, `*_eval.json`, `meta_eval.json`, `realworld_eval.json`, `hybrid_eval_results.json`, `all_models_eval.json` — laporan metrik & hasil uji.
- Folder `trained-*`, `clone-dashboard-*` — **semua versi model** hasil training/kloning.
- `hf-cache/models--*` — weights teacher & base DistilBERT (Git LFS).
- `requirements.txt` — dependensi Python.

Folder `.venv/`, `train-output*/` (checkpoint optimizer), dan cache dataset **tidak diunggah** (bisa diunduh/dibuat ulang).

## Menjalankan di komputer lain

1. Clone repo (perlu `git lfs install` agar file `.safetensors` terunduh dengan benar).
2. Buat virtual environment dan install dependensi:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\pip install -r requirements.txt
   ```
3. Sesuaikan path absolut `D:\phishing-email-ai` di `dashboard.py`, `detect_phishing.py`, `start_dashboard.bat` ke folder clone Anda:
   ```powershell
   .\.venv\Scripts\python.exe set_project_root.py
   ```
4. Jalankan dashboard:
   ```powershell
   .\start_dashboard.bat
   ```
   Atau: `.\.venv\Scripts\python.exe dashboard.py 7860`, lalu buka `http://127.0.0.1:7860`.

Bila `hf-cache/models--Auguzcht--securisense-phishing-detection` tidak ikut terunduh, teacher bisa diunduh ulang dari Hugging Face:
```powershell
.\.venv\Scripts\python.exe -c "from transformers import AutoModelForSequenceClassification, AutoTokenizer; m='Auguzcht/securisense-phishing-detection'; AutoTokenizer.from_pretrained(m, cache_dir='hf-cache'); AutoModelForSequenceClassification.from_pretrained(m, cache_dir='hf-cache')"
```

## Ringkasan performa (simulasi aman, link `example.invalid`)

| Evaluasi | Hybrid murni (aktif) | Meta lama (eksperimen) | Meta dataset (eksperimen) |
|---|---:|---:|---:|
| Suite 15 email | 14/15 | 15/15 | 13/15 |
| 10 guard/bypass | 6/10 | 9/10 | 7/10 |
| 10 pola real-world-inspired | 8/10 | 8/10 | — |

Keterbatasan: dioptimalkan untuk **Bahasa Inggris** (akurasi turun / false positive naik pada Bahasa Indonesia), hanya membaca teks (tidak memindai gambar/QR), dan masih bisa meloloskan shared-document phishing tertentu atau salah pada konfirmasi keamanan sah.

## Catatan keamanan

Semua contoh email dalam skrip evaluasi adalah **simulasi aman** dengan link dummy `example.invalid`. Tidak ada kredensial atau payload phishing sungguhan.
