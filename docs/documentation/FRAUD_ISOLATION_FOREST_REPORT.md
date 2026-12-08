# Laporan Evaluasi Model Fraud Detection (Isolation Forest)

## Ringkasan dan batas penggunaan
Dataset transaksi dan label benchmark dibuat secara sintetis. Metrik ini hanya memeriksa pola sintetis yang sengaja disisipkan, bukan kemampuan mendeteksi fraud nyata. Jangan gunakan hasil ini sebagai bukti performa produksi. Skor sigmoid adalah skor risiko hasil transformasi, bukan probabilitas fraud yang telah dikalibrasi.

## Spesifikasi
- **Algoritma:** `sklearn.ensemble.IsolationForest` dengan 200 estimator.
- **Fitur:** 46 fitur relasional; contamination parameter 0.05.
- **Sumber data:** `database/dataset/fraud/FCIP_Fraud_Synthetic_Training.csv`.
- **Data:** 66,630 transaksi NORMAL untuk train; 15,000 validation; 15,000 test (pemisahan kronologis 70/15/15).
- **Periode test:** 2026-11-13 08:02:17 s/d 2026-12-06 23:56:52.
- **Ambang prediksi:** 0.4903, dipilih dengan F1 pada validation (test tidak dipakai memilih ambang).

## Hasil held-out test
F1 SUSPICIOUS pada validation: **0.1532**.

| Metrik | Nilai |
|---|---:|
| Akurasi | 0.8671 |
| Baseline akurasi (semua NORMAL) | 0.9418 |
| ROC-AUC | 0.5336 |
| Average Precision (PR-AUC) | 0.0855 |
| Precision SUSPICIOUS | 0.1056 |
| Recall SUSPICIOUS | 0.1718 |
| F1 SUSPICIOUS | 0.1308 |
| False-positive rate NORMAL | 0.0899 |

Confusion matrix (baris aktual NORMAL/SUSPICIOUS, kolom prediksi NORMAL/SUSPICIOUS):

| Aktual / Prediksi | NORMAL | SUSPICIOUS |
|---|---:|---:|
| NORMAL | 12,857 | 1,270 |
| SUSPICIOUS | 723 | 150 |

## Kesimpulan
Model ini tetap lemah untuk mendeteksi label SUSPICIOUS pada benchmark tersebut. Akurasi perlu dibandingkan dengan baseline semua NORMAL karena label NORMAL dominan. Jangan gunakan skor model ini sebagai keputusan otomatis atau klaim probabilitas; pertahankan tinjauan analis dan evaluasi ulang dengan data fraud berlabel yang representatif.
