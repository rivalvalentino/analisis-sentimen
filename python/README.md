# Analisis Sentimen — Versi Python

Aplikasi web analisis sentimen teks bahasa Indonesia dengan alur lengkap 8 tahap, dibangun dengan **Flask + scikit-learn + imbalanced-learn + pandas**. Ini versi Python dari aplikasi Analisis Sentimen; versi statis untuk Vercel ada di folder induk repository ini.

## Alur

1. **Dataset** — unggah CSV/TSV/TXT/JSON/XLSX atau tempel teks; kolom teks/label/tanggal terdeteksi otomatis; tanpa label dilabeli leksikon Indonesia (termasuk negasi); ada tombol dataset contoh 300 baris.
2. **Pre-processing** — case folding, cleaning, tokenizing, normalisasi slang, stopword removal, stemming sederhana, dengan contoh tahap demi tahap.
3. **TF-IDF** — unigram/bigram, maks fitur, min DF, term teratas.
4. **Balancing** — SMOTE vs tanpa SMOTE, distribusi kelas sebelum/sesudah.
5. **Algoritma** — Multinomial Naive Bayes, Logistic Regression, SVM (LinearSVC), KNN, Decision Tree, Random Forest.
6. **Pengujian** — stratified k-fold cross validation (3/5/10) + holdout 80/20; confusion matrix; akurasi/precision/recall/F1 per kelas dan macro; metrik per fold.
7. **Perbandingan** — 6 algoritma × 2 skenario, penanda model terbaik, ekspor CSV.
8. **Visualisasi & Uji Teks** — distribusi sentimen, kata terbanyak per kelas, tren per bulan, prediksi teks baru dengan model terbaik, ekspor prediksi CSV.

TF-IDF dan SMOTE selalu di-fit hanya dari data latih (imblearn `Pipeline`), jadi skor uji tidak bocor dari data uji.

## Menjalankan lokal

```bash
cd python
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

Buka http://127.0.0.1:5000 lalu klik **Coba dataset contoh**.

## Deploy hosting Python

Versi ini butuh hosting Python (tidak bisa sebagai situs statis Vercel). Sudah disiapkan:

- `Procfile` untuk Railway/Heroku: `gunicorn app:app`
- `render.yaml` untuk Render (paket free; perhatikan Render bisa meminta verifikasi pembayaran untuk layanan tertentu)

Root directory deploy arahkan ke folder `python/`.

## Catatan

- Dataset dan eksperimen disimpan **di memori server per sesi** (dict sederhana berdasarkan header `X-Session-Id` dari browser). Data hilang saat server dimulai ulang dan tidak dibagikan antar sesi. Untuk produksi multi-pengguna, ganti dengan database.
- Maksimal 5.000 baris per dataset, unggahan maksimal 16 MB.
- Dataset contoh ada di `contoh/Contoh-Dataset-Sentimen.csv` (300 baris: 150 positif, 90 netral, 60 negatif).
