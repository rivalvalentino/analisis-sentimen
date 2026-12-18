# Analisis Sentimen

Aplikasi web statis analisis sentimen teks bahasa Indonesia dengan pipeline data mining lengkap. Semua diproses di browser pengunjung; data tidak diunggah ke server dan tidak tersimpan setelah halaman ditutup.

## Alur 8 tahap

1. **Dataset** — unggah CSV/TSV/TXT/JSON/Excel (.xlsx via SheetJS CDN) atau tempel teks; deteksi kolom teks/label/tanggal; tanpa label dilabeli otomatis leksikon sentimen Indonesia (termasuk negasi) dan bisa dikoreksi per baris. Ada tombol dataset contoh 300 ulasan berlabel (150 positif, 90 netral, 60 negatif). Maksimal 5.000 baris.
2. **Pre-processing** — case folding, cleaning URL/mention/hashtag/angka/tanda baca, tokenizing, normalisasi slang, stopword removal, stemming imbuhan sederhana, dengan contoh tahap demi tahap.
3. **TF-IDF** — unigram/bigram, maks fitur, min DF, term teratas, cuplikan matriks.
4. **Balancing** — distribusi kelas sebelum/sesudah SMOTE; SMOTE hanya pada vektor TF-IDF data latih.
5. **Algoritma & Pengujian** — Multinomial Naive Bayes, Logistic Regression, SVM linear, KNN, Decision Tree, Random Forest (semua diimplementasikan sendiri di JavaScript, tanpa pustaka ML). Stratified k-fold cross validation (k=3/5/10) plus holdout 80/20; TF-IDF dan SMOTE di-fit hanya dari data latih tiap fold. Confusion matrix, akurasi/precision/recall/F1 per kelas dan macro, metrik per fold.
6. **Perbandingan** — tabel 6 algoritma × 2 skenario (SMOTE/tanpa SMOTE), grafik F1, penanda model terbaik, ekspor CSV.
7. **Visualisasi** — donat distribusi sentimen, kata terbanyak per kelas, awan kata, tren sentimen per bulan bila ada tanggal.
8. **Uji Teks** — prediksi teks baru dengan model terbaik, ekspor prediksi ke CSV.

## Menjalankan lokal

Buka `index.html` di browser, atau server statis:

```bash
npx serve .
```

## Deploy

Situs statis murni (satu file `index.html`; SheetJS dari CDN hanya untuk membaca Excel). Di Vercel: import repository, framework preset "Other", tanpa build command, output directory root.
