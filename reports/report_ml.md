# 📊 Machine Learning Report
## Federated Credit Risk Analysis Model

**Date:** February 25, 2026  
**Dataset:** UCI German Credit Dataset (Statlog)  
**Model:** CreditMLP (Multi-Layer Perceptron)  
**Training Modes:** Centralized Baseline & Federated (FedAvg)

---

## 1. Dataset Overview

### 1.1 German Credit Dataset

| Property | Value |
|---|---|
| **Source** | UCI ML Repository — Statlog (German Credit) |
| **Samples** | 1,000 |
| **Features (raw)** | 20 (7 numeric + 13 categorical) |
| **Features (after encoding)** | ~61 (one-hot expanded) |
| **Target** | Binary: 1 = Bad credit risk, 0 = Good credit risk |
| **Class distribution** | ~70% Good (0), ~30% Bad (1) |

The dataset represents loan applicants with attributes such as checking account status, credit history, loan purpose, savings account,employment duration, personal demographics, and existing credit obligations. The class imbalance (70/30) reflects the real-world distribution in credit lending.

### 1.2 Preprocessing Pipeline

```
Raw Data (1000×20)
    ↓ Missing value imputation (median for numeric, mode for categorical)
    ↓ One-hot encoding (13 categorical columns → ~54 binary columns)
    ↓ StandardScaler normalization (7 numeric columns → zero mean, unit variance)
    ↓ Stratified train/test split (80/20)
    ↓ X_train: 800×61, X_test: 200×61
```

**Target binarization:**
- Original: 1 = Good credit → **0** (negative class)
- Original: 2 = Bad credit → **1** (positive class — the risk we detect)

**Class imbalance handling:**
- `pos_weight = n_negative / n_positive ≈ 2.33`
- Applied to `BCEWithLogitsLoss` in centralized training
- Ensures the model learns to detect bad credit cases, not just predict "good" always

---

## 2. Model Architecture

### 2.1 CreditMLP

```
Input Layer       [61 features]
    ↓
Linear(61 → 128) + BatchNorm1d(128) + ReLU + Dropout(0.3)
    ↓
Linear(128 → 64) + BatchNorm1d(64)  + ReLU + Dropout(0.3)
    ↓
Linear(64 → 32)  + BatchNorm1d(32)  + ReLU + Dropout(0.3)
    ↓
Linear(32 → 1)   [raw logit]
    ↓
BCEWithLogitsLoss (training) / Sigmoid → threshold 0.5 (inference)
```

| Component | Rationale |
|---|---|
| **BatchNorm1d** | Reduces internal covariate shift, stabilizes training |
| **ReLU** | Non-saturating activation; faster convergence than sigmoid/tanh |
| **Dropout(0.3)** | Prevents co-adaptation; reduces overfitting on 800-sample train set |
| **Kaiming (He) init** | Optimal variance preservation for ReLU networks |
| **BCEWithLogitsLoss** | Numerically stable: uses log-sum-exp trick internally |
| **Gradient clipping (≤1.0)** | Prevents exploding gradients, especially important in FL |

**Total parameters: ~18,753 trainable**

### 2.2 Loss Function

`L(y, z_hat) = -[y · log(σ(z_hat)) + (1-y) · log(1 - σ(z_hat))]`

where `z_hat` is the raw logit output and `σ` is the sigmoid function.

**With L2 regularization (weight_decay=1e-4):**

`L_total = L_BCE + λ · ||w||²`

### 2.3 Hyperparameters

| Parameter | Centralized | Federated (per client) |
|---|---|---|
| Optimizer | Adam | Adam |
| Learning rate | 0.001 | 0.001 |
| Weight decay (L2) | 1e-4 | 1e-4 |
| Batch size | 32 | 32 |
| Epochs | 50 | 3 (per round) |
| LR scheduler | ReduceLROnPlateau | — |
| Dropout | 0.3 | 0.3 |

---

## 3. Centralized Training Results

### 3.1 Training Curves

![Centralized Training Curves](file:///C:/Users/Devam%20Shah/Downloads/federated%20credit%20risk/outputs/plots/centralized_training_curves.png)
*Figure 1: Centralized training and validation loss/accuracy curves over 50 epochs. Loss converges around epoch 25.*

### 3.2 Final Metrics

| Metric | Value |
|---|---|
| **Accuracy** | **78.50%** |
| **Precision** (Bad Credit) | 63.08% |
| **Recall** (Bad Credit) | 68.33% |
| **F1-Score** (Bad Credit) | 65.60% |
| **ROC-AUC** | **81.54%** |
| Training time | 6.34s |

### 3.3 Classification Report

```
              precision    recall  f1-score   support

 Good Credit       0.86      0.83      0.84       140
  Bad Credit       0.63      0.68      0.66        60

    accuracy                           0.79       200
   macro avg       0.75      0.76      0.75       200
weighted avg       0.79      0.79      0.79       200
```

### 3.4 Confusion Matrix Analysis

![Confusion Matrices](file:///C:/Users/Devam%20Shah/Downloads/federated%20credit%20risk/outputs/plots/confusion_matrices.png)
*Figure 2: Normalized confusion matrices — Centralized (left) vs Federated (right).*

**Centralized confusion matrix:**
| | Predicted Good | Predicted Bad |
|---|---|---|
| **Actual Good** | 116 (TN) | 24 (FP) |
| **Actual Bad** | 19 (FN) | 41 (TP) |

- **False Negative Rate = 19/60 = 31.7%** — bad credit applicants approved
- **False Positive Rate = 24/140 = 17.1%** — good applicants rejected

---

## 4. Federated Training Results

### 4.1 Convergence Curves

![FL Accuracy vs Rounds](file:///C:/Users/Devam%20Shah/Downloads/federated%20credit%20risk/outputs/plots/fl_accuracy_vs_rounds.png)
*Figure 3: Federated accuracy across 30 rounds vs centralized baseline (dashed). FedAvg converges within ~15 rounds.*

![Loss vs Rounds](file:///C:/Users/Devam%20Shah/Downloads/federated%20credit%20risk/outputs/plots/loss_vs_rounds.png)
*Figure 4: FL loss per round vs centralized training loss (x-axis scaled to same range).*

### 4.2 Final Metrics

| Metric | Value |
|---|---|
| **Accuracy** | **78.00%** |
| **Precision** (Bad Credit) | 69.05% |
| **Recall** (Bad Credit) | 48.33% |
| **F1-Score** (Bad Credit) | 56.86% |
| **ROC-AUC** | **79.93%** |
| FL rounds | 30 |
| Local epochs/round | 3 |

**Federated confusion matrix:**
| | Predicted Good | Predicted Bad |
|---|---|---|
| **Actual Good** | 127 (TN) | 13 (FP) |
| **Actual Bad** | 31 (FN) | 29 (TP) |

---

## 5. ROC Curve Analysis

![ROC Curves](file:///C:/Users/Devam%20Shah/Downloads/federated%20credit%20risk/outputs/plots/roc_curves.png)
*Figure 5: ROC curves. Centralized AUC=0.815, Federated AUC=0.799. Both substantially beat random (AUC=0.5).*

---

## 6. Full Comparison

![Metric Comparison](file:///C:/Users/Devam%20Shah/Downloads/federated%20credit%20risk/outputs/plots/centralized_vs_federated_metrics.png)
*Figure 6: All 5 key metrics side-by-side.*

| Metric | Centralized | Federated | Gap |
|---|---|---|---|
| **Accuracy** | 78.50% | 78.00% | -0.50% |
| **Precision** | 63.08% | **69.05%** | +5.97% |
| **Recall** | **68.33%** | 48.33% | -20.00% |
| **F1-Score** | **65.60%** | 56.86% | -8.74% |
| **ROC-AUC** | **81.54%** | 79.93% | -1.61% |

### Key Takeaways

1. **Accuracy gap: 0.5%** — FedAvg achieves 99.4% of centralized accuracy without sharing raw data
2. **Precision higher for federated (+5.97%)** — more conservative, fewer false alarms
3. **Recall lower for federated (-20%)** — misses more bad credit cases; caused by absence of class-weighted loss in federated clients
4. **ROC-AUC gap: 1.6%** — near-equivalent discriminative ability threshold-independently

---

## 7. Data Partition Analysis

![Partition Distribution](file:///C:/Users/Devam%20Shah/Downloads/federated%20credit%20risk/outputs/plots/partition_distribution.png)
*Figure 7: IID (balanced) vs Non-IID Dirichlet α=0.5 (heterogeneous) data distribution across 5 bank clients.*

**Non-IID Dirichlet partitioning** simulates banks with different customer profiles:
- For each class c, proportions `p_c ~ Dir(α)` across clients
- Small α → more skewed distributions → slower convergence, higher variance
- Non-IID is well-established to degrade FedAvg convergence by 30-50%

---

## 8. Presentation Outline — ML Track

```
Slide 1: Problem Statement
Slide 2: Dataset & Preprocessing (IID vs Non-IID)
Slide 3: CreditMLP Architecture + Loss derivation
Slide 4: Centralized Training Results (Fig 1, Table)
Slide 5: Federated Training Results (Fig 3, Fig 4)
Slide 6: Model Comparison (Fig 5, Fig 6, Fig 2)
Slide 7: Conclusions & Future Work
```

---

## 9. Future Work

| Limitation | Solution |
|---|---|
| No class weighting in FL | Global weighted loss (FedProx variant) |
| Fixed architecture | Per-client NAS |
| No formal privacy guarantee | Differential Privacy (Gaussian mechanism) |
| Synchronous FL | Async FL for straggler robustness |
