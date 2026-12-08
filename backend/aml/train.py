"""FCIP AML Random Forest Training Pipeline.

Trains a regularized, anti-overfitting Supervised Random Forest Classifier
on relational transaction features for AML compliance and typology detection.
Run via: python -m backend.aml.train
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
import time
import warnings

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import joblib
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from backend.aml.random_forest import CATEGORICAL, FEATURES, NUMERIC
from backend.config.paths import AML_MODELS_DIR, PROJECT_ROOT as CONFIG_ROOT
from backend.services.training_data import load_and_enrich_data
from backend.services.model_thresholds import select_f1_threshold


def make_pipeline() -> Pipeline:
    """Create regularized Random Forest preprocessing + classifier pipeline."""
    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median", add_indicator=False))
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    prep = ColumnTransformer([
        ("numeric", numeric_pipe, NUMERIC),
        ("categorical", categorical_pipe, CATEGORICAL),
    ])
    clf = RandomForestClassifier(
        n_estimators=150,
        max_depth=10,
        min_samples_leaf=4,
        min_samples_split=10,
        max_features="sqrt",
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    return Pipeline([("preprocessor", prep), ("classifier", clf)])


def train_aml_model(max_rows: int | None = 100000):
    """Train the AML Random Forest model and persist artifacts to backend/models/aml/."""
    t_start = time.time()
    AML_MODELS_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("MEMULAI PELATIHAN MODEL AML RANDOM FOREST (SUPERVISED REGULARIZED)")
    print("=" * 70)

    df = load_and_enrich_data(max_rows=max_rows)
    print(f"Total baris dimuat: {len(df):,}")

    labelled = df[df["scenario_label"].astype(str).str.upper().isin(["NORMAL", "SUSPICIOUS"])].copy()
    labelled["target"] = (labelled["scenario_label"].astype(str).str.upper() == "SUSPICIOUS").astype(int)
    labelled = labelled.sort_values(["_tx_time", "transaction_id"], kind="mergesort").reset_index(drop=True)

    train_end = int(len(labelled) * 0.70)
    validation_end = int(len(labelled) * 0.85)
    train = labelled.iloc[:train_end]
    validation = labelled.iloc[train_end:validation_end]
    test = labelled.iloc[validation_end:]
    if min(len(train), len(validation), len(test)) == 0:
        raise ValueError("Data berlabel terlalu sedikit untuk split train/validation/test kronologis.")
    if any(part["target"].nunique() != 2 for part in (train, validation, test)):
        raise ValueError("Setiap split kronologis harus memiliki label NORMAL dan SUSPICIOUS.")
    print(f"Train baris: {len(train):,} ({str(train['_tx_time'].min())} s/d {str(train['_tx_time'].max())})")
    print(f"Validation baris: {len(validation):,} ({str(validation['_tx_time'].min())} s/d {str(validation['_tx_time'].max())})")
    print(f"Test baris:  {len(test):,} ({str(test['_tx_time'].min())} s/d {str(test['_tx_time'].max())})")
    print(f"Distribusi label train: NORMAL={int((train['target']==0).sum())}, SUSPICIOUS={int((train['target']==1).sum())}")
    print(f"Distribusi label validation: NORMAL={int((validation['target']==0).sum())}, SUSPICIOUS={int((validation['target']==1).sum())}")
    print(f"Distribusi label test:  NORMAL={int((test['target']==0).sum())}, SUSPICIOUS={int((test['target']==1).sum())}")

    X_train, y_train = train[FEATURES], train["target"]
    X_validation, y_validation = validation[FEATURES], validation["target"]
    X_test, y_test = test[FEATURES], test["target"]

    print("\nMelatih Pipeline Random Forest...")
    t_fit = time.time()
    model = make_pipeline()
    model.fit(X_train, y_train)
    print(f"Pelatihan selesai dalam {time.time() - t_fit:.2f} detik.")

    validation_scores = model.predict_proba(X_validation)[:, 1]
    threshold = select_f1_threshold(y_validation, validation_scores)
    validation_predictions = (validation_scores >= threshold).astype(int)
    validation_f1 = float(f1_score(y_validation, validation_predictions, zero_division=0))
    model.decision_threshold_ = threshold

    prob_train = model.predict_proba(X_train)[:, 1]
    pred_train = (prob_train >= threshold).astype(int)
    auc_train = float(roc_auc_score(y_train, prob_train))
    f1_train = float(f1_score(y_train, pred_train, zero_division=0))

    prob_test = model.predict_proba(X_test)[:, 1]
    pred_test = (prob_test >= threshold).astype(int)
    auc_test = float(roc_auc_score(y_test, prob_test))
    pr_auc_test = float(average_precision_score(y_test, prob_test))
    f1_test = float(f1_score(y_test, pred_test, zero_division=0))

    cm = confusion_matrix(y_test, pred_test, labels=[0, 1])
    report = classification_report(
        y_test, pred_test, labels=[0, 1], target_names=["NORMAL", "SUSPICIOUS"], output_dict=True, zero_division=0
    )

    overfitting_gap = abs(auc_train - auc_test)
    false_positive_rate = float(cm[0, 1] / cm[0].sum()) if cm[0].sum() else 0.0
    print("\nHASIL EVALUASI AML RANDOM FOREST:")
    print(f"- Train ROC-AUC: {auc_train:.4f} | Test ROC-AUC: {auc_test:.4f} (Gap: {overfitting_gap:.4f})")
    print(f"- Precision NORMAL: {report['NORMAL']['precision']:.4f} | Recall NORMAL: {report['NORMAL']['recall']:.4f}")
    print(f"- Precision SUSPICIOUS: {report['SUSPICIOUS']['precision']:.4f} | Recall SUSPICIOUS: {report['SUSPICIOUS']['recall']:.4f}")

    metrics = {
        "model_name": "FCIP_AML_RandomForest",
        "algorithm": "RandomForestClassifier",
        "parameters": {
            "n_estimators": 150,
            "max_depth": 10,
            "min_samples_split": 10,
            "min_samples_leaf": 4,
            "class_weight": "balanced",
            "random_state": 42,
        },
        "feature_count": len(FEATURES),
        "split_method": "Chronological 70% train / 15% validation / 15% test",
        "threshold_policy": "F1 maximization on validation split",
        "decision_threshold": round(threshold, 6),
        "validation_rows": len(validation),
        "validation_f1_suspicious": round(validation_f1, 4),
        "train_rows": len(train),
        "test_rows": len(test),
        "train_roc_auc": round(auc_train, 4),
        "train_f1": round(f1_train, 4),
        "test_roc_auc": round(auc_test, 4),
        "test_pr_auc": round(pr_auc_test, 4),
        "test_f1_suspicious": round(f1_test, 4),
        "overfitting_generalization_gap": round(overfitting_gap, 4),
        "precision_normal": round(report["NORMAL"]["precision"], 4),
        "recall_normal": round(report["NORMAL"]["recall"], 4),
        "false_positive_rate_normal": round(false_positive_rate, 4),
        "f1_normal": round(report["NORMAL"]["f1-score"], 4),
        "precision_suspicious": round(report["SUSPICIOUS"]["precision"], 4),
        "recall_suspicious": round(report["SUSPICIOUS"]["recall"], 4),
        "f1_suspicious": round(report["SUSPICIOUS"]["f1-score"], 4),
        "confusion_matrix": cm.tolist(),
        "classification_report": report,
    }

    p_primary = AML_MODELS_DIR / "fcip_aml_random_forest_pipeline.joblib"
    joblib.dump(model, p_primary)
    print(f"\nModel tersimpan di:\n- {p_primary}")

    m_primary = AML_MODELS_DIR / "fcip_model_metrics.json"
    m_json = json.dumps(metrics, indent=2)
    m_primary.write_text(m_json, encoding="utf-8")
    (AML_MODELS_DIR / "AML_RANDOM_FOREST_METRICS.json").write_text(m_json, encoding="utf-8")
    print(f"\nMetrik tersimpan di:\n- {m_primary}")

    report_md = f"""# Laporan Evaluasi Model AML (Random Forest)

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
- **Ambang keputusan:** {threshold:.4f}, dipilih dengan F1 pada validation (test tidak dipakai memilih ambang)

## 3. Train vs Test Gap
| Metrik Evaluasi | Data Latih (Train) | Data Uji (Test) | Selisih (Gap) | Status Generalisasi |
|---|---:|---:|---:|:---:|
| **ROC-AUC** | **{auc_train:.4f}** | **{auc_test:.4f}** | **{overfitting_gap:.4f}** | Perlu pemantauan |
| **F1-Score (SUSPICIOUS)** | **{f1_train:.4f}** | **{f1_test:.4f}** | **{abs(f1_train - f1_test):.4f}** | Perlu pemantauan |

## 4. Evaluasi Kinerja per Kelas (Held-out Test)
| Kelas Transaksi | Precision | Recall | F1-Score | Support (Baris Uji) |
|---|---:|---:|---:|---:|
| **NORMAL** | **{report['NORMAL']['precision']:.4f}** | **{report['NORMAL']['recall']:.4f}** | **{report['NORMAL']['f1-score']:.4f}** | {int(report['NORMAL']['support']):,} |
| **SUSPICIOUS** | **{report['SUSPICIOUS']['precision']:.4f}** | **{report['SUSPICIOUS']['recall']:.4f}** | **{report['SUSPICIOUS']['f1-score']:.4f}** | {int(report['SUSPICIOUS']['support']):,} |
| **Akurasi Global** | - | - | **{report['accuracy']:.4f}** | {len(test):,} |

F1 SUSPICIOUS pada validation adalah **{validation_f1:.4f}**. False-positive rate pada baris aktual NORMAL adalah **{false_positive_rate:.4f}** (FP / seluruh NORMAL). Evaluasi pada data produksi berlabel tetap diperlukan untuk mengukur beban investigasi dan kemampuan generalisasi.

## 5. Confusion Matrix (Held-out Test)
| Aktual / Prediksi | Prediksi NORMAL | Prediksi SUSPICIOUS |
|---|---:|---:|
| **Aktual NORMAL** | {cm[0][0]:,} | {cm[0][1]:,} |
| **Aktual SUSPICIOUS** | {cm[1][0]:,} | {cm[1][1]:,} |
"""
    (CONFIG_ROOT / "AML_RANDOM_FOREST_REPORT.md").write_text(report_md, encoding="utf-8")
    docs_dir = CONFIG_ROOT / "docs" / "documentation"
    if (CONFIG_ROOT / "docs").exists():
        docs_dir.mkdir(parents=True, exist_ok=True)
        (docs_dir / "AML_RANDOM_FOREST_REPORT.md").write_text(report_md, encoding="utf-8")
    print(f"\nSeluruh proses selesai dalam {time.time() - t_start:.2f} detik.")
    return metrics


if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=FutureWarning)
    train_aml_model()
