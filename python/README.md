# Analisis Sentimen — Versi Python

Aplikasi web analisis sentimen teks bahasa Indonesia dengan alur lengkap 8 tahap, dibangun dengan **Flask + scikit-learn + imbalanced-learn + pandas**. Ini versi Python dari aplikasi Analisis Sentimen; versi statis untuk Vercel ada di folder induk repository ini.

## Alur

1. **Dataset** — unggah CSV/TSV/TXT/JSON/XLSX atau tempel teks; kolom teks/label/tanggal terdeteksi otomatis; tanpa label dilabeli leksikon Indonesia (termasuk negasi); ada tombol dataset contoh 300 baris. **Label bisa dikoreksi per baris** lewat dropdown di tabel dataset (dengan pencarian), lalu disimpan.
2. **Pre-processing** — case folding, cleaning, tokenizing, normalisasi slang, stopword removal, stemming sederhana, dengan contoh tahap demi tahap dan kata terbanyak.
3. **TF-IDF** — unigram/bigram, maks fitur, min DF, term teratas, cuplikan matriks.
4. **Balancing** — SMOTE vs tanpa SMOTE, distribusi kelas sebelum/sesudah.
5. **Algoritma** — Multinomial Naive Bayes, Logistic Regression, SVM (LinearSVC), KNN, Decision Tree, Random Forest.
6. **Pengujian** — stratified k-fold cross validation (3/5/10) + holdout 80/20; confusion matrix; akurasi/precision/recall/F1 per kelas dan macro; metrik per fold.
7. **Perbandingan** — 6 algoritma × 2 skenario, penanda model terbaik, ekspor CSV, dan **laporan A4 siap cetak** (ringkasan, distribusi, tabel perbandingan, confusion matrix model terbaik, kesimpulan; tombol cetak/simpan PDF).
8. **Visualisasi & Uji Teks** — donat distribusi sentimen, kata terbanyak per kelas, **awan kata per kelas**, tren sentimen per bulan, prediksi teks baru dengan model terbaik, ekspor prediksi CSV.

TF-IDF dan SMOTE selalu di-fit hanya dari data latih (imblearn `Pipeline`), jadi skor uji tidak bocor dari data uji.

## Penyimpanan permanen (SQLite)

Dataset dan hasil eksperimen disimpan di **SQLite** (`data/analisis_sentimen.db`, dibuat otomatis, masuk `.gitignore`), terpisah per sesi browser (`X-Session-Id`). Data tetap ada setelah server dimulai ulang: daftar dataset/eksperimen tersimpan muncul di tahap Dataset dan bisa **dibuka lagi** (model terbaik dilatih ulang otomatis) atau **dihapus**. Lokasi database bisa diganti lewat variabel lingkungan `ANALISIS_SENTIMEN_DB`.

Catatan deploy: di hosting dengan filesystem sementara (mis. Render free), file SQLite bisa hilang saat instance diganti; untuk produksi, arahkan `ANALISIS_SENTIMEN_DB` ke disk persisten.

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

## API

| Endpoint | Fungsi |
| --- | --- |
| `POST /api/dataset` | Unggah file / tempel teks / dataset contoh; tersimpan ke SQLite |
| `POST /api/dataset/label` | Koreksi label per baris (`{changes:[{index,label}]}`) |
| `GET /api/saved` | Daftar dataset & eksperimen tersimpan |
| `POST /api/saved/dataset/<id>/open` · `DELETE /api/saved/dataset/<id>` | Buka / hapus dataset tersimpan |
| `POST /api/saved/experiment/<id>/open` · `DELETE /api/saved/experiment/<id>` | Buka / hapus eksperimen tersimpan |
| `POST /api/preprocess` | Contoh pre-processing tahap demi tahap |
| `POST /api/experiment` | Jalankan 6 algoritma × 2 skenario; hasil tersimpan ke SQLite |
| `GET /api/visualisasi` | Distribusi, kata per kelas, awan kata, tren bulanan |
| `POST /api/predict` | Prediksi teks baru dengan model terbaik |
| `GET /api/report` (atau `/laporan`) | Laporan A4 siap cetak |
| `GET /api/export/perbandingan.csv` · `/api/export/prediksi.csv` | Ekspor CSV |
| `GET /api/health` | Status aplikasi |

## Catatan

- Maksimal 5.000 baris per dataset, unggahan maksimal 16 MB.
- Dataset contoh ada di `contoh/Contoh-Dataset-Sentimen.csv` (300 baris: 150 positif, 90 netral, 60 negatif).
