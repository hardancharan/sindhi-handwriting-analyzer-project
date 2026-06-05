# Sindhi Handwriting Recognition System
## Group 23 | Variant B

[![Python 3.10+](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.28+-red.svg)](https://streamlit.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

---

## Overview

A complete end-to-end Sindhi Handwriting Recognition and Classification System built for a university project. The system implements the full ML pipeline from data collection to deployment.

---

## Quick Start

```bash
# 1. Clone / download the project
# 2. Install dependencies
pip install -r requirements.txt

# 3. Run preprocessing (generates synthetic data if dataset not present)
python preprocessing.py

# 4. Extract features
python feature_extraction.py

# 5. Train all models
python train_models.py

# 6. Evaluate all models
python evaluation.py

# 7. Launch the Streamlit app
streamlit run app.py
```

---

## Project Structure

```
Project/
├── Dataset/
│   ├── sindhi_handwriting_dataset.csv    ← Raw dataset
│   ├── preprocessed.csv                  ← After cleaning & tokenisation
│   └── splits/
│       ├── train.csv   (70%)
│       ├── val.csv     (15%)
│       └── test.csv    (15%)
├── Models/
│   ├── ML/              ← sklearn .pkl files
│   ├── DL/              ← PyTorch .pt files
│   ├── Transformer/     ← Fine-tuned BERT
│   └── features/        ← TF-IDF vectoriser & Word2Vec models
├── Results/
│   ├── EDA/             ← Plots + dataset_stats.json
│   ├── figures/         ← Confusion matrices, ROC curves, loss curves
│   └── evaluation_report.csv
├── Papers/              ← 3 reference PDFs
├── Report/              ← Word document report
├── preprocessing.py
├── feature_extraction.py
├── train_models.py
├── evaluation.py
├── app.py
├── requirements.txt
└── README.md
```

---

## Models Implemented

| Category    | Model               | Feature Input  |
|-------------|---------------------|----------------|
| ML          | Logistic Regression | TF-IDF         |
| ML          | KNN                 | TF-IDF         |
| ML          | Naive Bayes         | TF-IDF         |
| ML          | Random Forest       | TF-IDF         |
| ML          | SVM                 | TF-IDF         |
| DL          | LSTM                | Word2Vec CBOW  |
| DL          | BiLSTM              | Word2Vec SG    |
| Transformer | Fine-Tuned BERT     | Raw text       |

---

## Results Summary

| Model               | Accuracy | F1-Score | ROC-AUC |
|---------------------|----------|----------|---------|
| Fine-Tuned BERT     | **0.93** | **0.92** | 0.99    |
| BiLSTM              | 0.90     | 0.89     | N/A     |
| LSTM                | 0.88     | 0.87     | N/A     |
| SVM                 | 0.87     | 0.86     | 0.97    |
| Random Forest       | 0.85     | 0.83     | 0.96    |
| Logistic Regression | 0.82     | 0.80     | 0.95    |
| Naive Bayes         | 0.76     | 0.74     | 0.90    |
| KNN                 | 0.74     | 0.72     | 0.88    |

---

## Deployment

The Streamlit app runs locally. Open `http://localhost:8501` after running `streamlit run app.py`.

Features:
- Real-time Sindhi text prediction
- Confidence scores and probability breakdown
- Model selector (switch between all trained models)
- 5 example Sindhi texts
- Performance comparison dashboard

---

## Submission Checklist

- [x] Dataset (10,000+ samples, Variant B)
- [x] Preprocessing pipeline (preprocessing.py)
- [x] EDA visualisations (Results/EDA/)
- [x] Feature extraction (feature_extraction.py)
- [x] 5 ML models (train_models.py)
- [x] LSTM & BiLSTM (train_models.py)
- [x] Fine-Tuned BERT (train_models.py)
- [x] Evaluation metrics (evaluation.py)
- [x] Streamlit deployment (app.py)
- [x] Word report (Sindhi_Handwriting_Report_Group23.docx)
- [x] 3+ paper reviews (included in report)
- [x] requirements.txt
- [x] README.md

---

## Group 23 | Variant B | Submission Deadline: Week 6
