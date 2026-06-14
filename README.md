# Breast Cancer Diagnosis: Comparative Analysis of ML and Deep Learning Methods

A comprehensive comparative study of classical Machine Learning and Deep Learning approaches for breast cancer detection, evaluated across two independent datasets and modalities — structured clinical data and histopathological image patches.

---

## Overview

This project benchmarks ML classifiers against Deep Learning architectures to identify which approach is most suitable for breast cancer diagnosis in different clinical settings. The work is structured as a dual-track analysis:

- **Track 1 — Structured/Clinical Data (WBCD):** 5 ML models + 4 DL models compared head-to-head on tabular data
- **Track 2 — Histopathological Images (IDC):** 3 deep learning architectures including two transfer learning models

---

## Repository Structure

```
breast-cancer-ml-dl-methods-analysis/
│
├── WBCD_COMPARISON.ipynb          # ML + DL comparative analysis — Wisconsin dataset
├── HISTOPATHOLOGY.ipynb           # DL comparative analysis — IDC histopathology image patches
└── README.md
```

---

## Track 1 — ML vs DL on Wisconsin Breast Cancer Dataset (WBCD)

**Dataset:** Wisconsin Breast Cancer Dataset (`sklearn.datasets`)
- 569 samples · 30 features · Binary classification: Malignant (0) / Benign (1)
- 212 malignant (37.3%) · 357 benign (62.7%)

**Preprocessing**
- Log1p transform on skewed features → StandardScaler normalisation
- Stratified 80/20 train-test split · 5-Fold Stratified Cross-Validation

---

### ML Models — Results

| Model | CV Acc (mean ± std) | Test Acc | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.9802 ± 0.0082 | 0.9737 | 0.9859 | 0.9722 | 0.9790 | 0.9954 |
| SVM (RBF) | 0.9692 ± 0.0128 | 0.9737 | 0.9859 | 0.9722 | 0.9790 | 0.9950 |
| KNN (k=7) | 0.9692 ± 0.0201 | 0.9649 | 0.9595 | 0.9861 | 0.9726 | 0.9952 |
| Random Forest | 0.9626 ± 0.0179 | 0.9474 | 0.9583 | 0.9583 | 0.9583 | 0.9931 |
| Decision Tree | 0.9231 ± 0.0120 | 0.9211 | 0.9565 | 0.9167 | 0.9362 | 0.9163 |

> **Best ML Model:** Logistic Regression & SVM (tied) — F1: 0.9790, AUC: 0.9954 / 0.9950

---

### DL Models on WBCD — Results

| Model | Test Acc | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| MLP | 0.9474 | 0.9853 | 0.9306 | 0.9571 | 0.9944 |
| ResNet MLP | 0.9386 | 0.9710 | 0.9306 | 0.9504 | 0.9931 |
| Attention-MLP | 0.8860 | 0.9155 | 0.9028 | 0.9091 | 0.9669 |
| 1-D CNN | 0.8596 | 0.9516 | 0.8194 | 0.8806 | 0.9729 |

---

### Full ML vs DL Comparison — WBCD

| Model | Type | Test Acc | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|---|
| Logistic Regression | ML | 0.9737 | 0.9859 | 0.9722 | 0.9790 | 0.9954 |
| SVM (RBF) | ML | 0.9737 | 0.9859 | 0.9722 | 0.9790 | 0.9950 |
| KNN (k=7) | ML | 0.9649 | 0.9595 | 0.9861 | 0.9726 | 0.9952 |
| Random Forest | ML | 0.9474 | 0.9583 | 0.9583 | 0.9583 | 0.9931 |
| MLP | DL | 0.9474 | 0.9853 | 0.9306 | 0.9571 | 0.9944 |
| ResNet MLP | DL | 0.9386 | 0.9710 | 0.9306 | 0.9504 | 0.9931 |
| Decision Tree | ML | 0.9211 | 0.9565 | 0.9167 | 0.9362 | 0.9163 |
| Attention-MLP | DL | 0.8860 | 0.9155 | 0.9028 | 0.9091 | 0.9669 |
| 1-D CNN | DL | 0.8596 | 0.9516 | 0.8194 | 0.8806 | 0.9729 |

> **Key Finding:** On structured tabular data, classical ML (Logistic Regression, SVM) outperforms or matches all DL architectures, with significantly less complexity.

---

## Track 2 — Deep Learning on IDC Histopathological Images

**Dataset:** IDC Breast Histopathology Images (Kaggle — Paul Mooney)
- 50×50 px H&E stained tissue patches · Benign (0) / Malignant IDC (1)
- Balanced subset: 3,000 benign + 3,000 malignant (6,000 total)
- Split: 70% Train (4,200) · 15% Val (900) · 15% Test (900)

**Augmentation:** Random horizontal/vertical flips · Rotation ±10% · Zoom ±10% · Class-weight balancing

---

### DL Models — Architecture Summary

| Model | Input Size | Strategy | Architecture |
|---|---|---|---|
| Baseline CNN | 128×128 | Trained from scratch | 4× Conv2D → MaxPool → Dense |
| EfficientNetB0 | 224×224 | Transfer Learning (frozen) | ImageNet backbone + custom head |
| DenseNet121 | 224×224 | 2-Phase fine-tuning | Frozen head → unfreeze last 50 layers |

> Results for the histopathology models are computed at runtime. Run `HISTOPATHOLOGY.ipynb` on Google Colab (GPU) to reproduce all metrics, confusion matrices, ROC curves, and training plots.

---

## Technologies

| Category | Tools |
|---|---|
| Language | Python 3 |
| ML | Scikit-learn |
| DL | TensorFlow 2 / Keras |
| Pre-trained Models | EfficientNetB0, DenseNet121 (ImageNet weights) |
| Data Processing | NumPy, Pandas |
| Visualisation | Matplotlib, Seaborn |
| Environment | Google Colab (GPU runtime) |
| Data Sources | `sklearn.datasets` (WBCD) · Kaggle API (IDC) |

---

## How to Run

**Track 1 — WBCD (ML + DL):**
> Open `WBCD_COMPARISON.ipynb` in Google Colab or Jupyter. The Wisconsin dataset loads automatically via `sklearn.datasets`. Run all cells top to bottom — no downloads needed.

**Track 2 — Histopathology (DL):**
> Open `HISTOPATHOLOGY.ipynb` in Google Colab with **GPU runtime** (`Runtime → Change runtime type → GPU`). Upload your `kaggle.json` API key. The notebook downloads and preprocesses the IDC dataset automatically.

---

## Key Design Decisions

- **Recall prioritised:** In cancer diagnosis, false negatives (missed malignancies) are clinically more dangerous than false positives. Recall and AUC are treated as primary metrics.
- **Class imbalance handling:** Stratified splitting on WBCD; class-weight balancing on the IDC image dataset.
- **Two-phase fine-tuning (DenseNet121):** Phase 1 trains only the classification head with backbone frozen. Phase 2 unfreezes the last 50 layers for domain adaptation to histopathological H&E staining patterns.
- **Log transform (WBCD):** Applied before scaling to reduce skewness in geometric features (area, perimeter), improving convergence for linear and distance-based models.

---

*This project is part of a comparative research paper on ML vs DL methods for medical image and clinical data classification.*
