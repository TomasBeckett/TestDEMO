# Laporan Evaluasi Model AML (Random Forest)

## 1. Ringkasan Eksekutif
Model AML (*Anti-Money Laundering*) menggunakan **Supervised Random Forest Classifier**. Evaluasi memakai pemisahan kronologis 70/15/15 pada benchmark berlabel; hasil sintetis bukan bukti performa pada transaksi fraud nyata atau data produksi.

## 2. Spesifikasi Model & Hyperparameter
- **Algoritma:** `sklearn.ensemble.RandomForestClassifier`
- **Fitur Input:** 46 Fitur Relasional (20 Fitur Numerik & 26 Fitur Kategorikal)
- **Estimators:** 150 trees
- **Max Depth:** 10
- **Min Samples Leaf:** 4
- **Min Samples Split:** 10
- **Class Weight:** `balanced`
- **Pemisahan Data:** 70% awal (*Train*) / 15% berikutnya (*Validation*) / 15% terakhir (*Test*)
- **Ambang keputusan:** 0.7471, dipilih dengan F1 pada validation (test tidak dipakai memilih ambang)

## 3. Train vs Test Gap
| Metrik Evaluasi | Data Latih (Train) | Data Uji (Test) | Selisih (Gap) | Status Generalisasi |
|---|---:|---:|---:|:---:|
| **ROC-AUC** | **0.9999** | **0.9998** | **0.0001** | Perlu pemantauan |
| **F1-Score (SUSPICIOUS)** | **0.9797** | **0.9765** | **0.0032** | Perlu pemantauan |

## 4. Evaluasi Kinerja per Kelas (Held-out Test)
| Kelas Transaksi | Precision | Recall | F1-Score | Support (Baris Uji) |
|---|---:|---:|---:|---:|
| **NORMAL** | **0.9985** | **0.9986** | **0.9985** | 14,127 |
| **SUSPICIOUS** | **0.9771** | **0.9759** | **0.9765** | 873 |
| **Akurasi Global** | - | - | **0.9973** | 15,000 |

F1 SUSPICIOUS pada validation adalah **0.9802**. False-positive rate pada baris aktual NORMAL adalah **0.0014** (FP / seluruh NORMAL). Evaluasi pada data produksi berlabel tetap diperlukan untuk mengukur beban investigasi dan kemampuan generalisasi.

## 5. Confusion Matrix (Held-out Test)
| Aktual / Prediksi | Prediksi NORMAL | Prediksi SUSPICIOUS |
|---|---:|---:|
| **Aktual NORMAL** | 14,107 | 20 |
| **Aktual SUSPICIOUS** | 21 | 852 |
