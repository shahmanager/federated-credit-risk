# Federated Credit Risk Analysis Model

> **Academic-grade implementation of Federated Averaging (FedAvg) applied to credit risk classification using the German Credit Dataset.**

---

## Overview

This project demonstrates both **machine learning correctness** and **distributed/federated computing principles** by implementing a complete Federated Learning system where multiple simulated bank clients collaboratively train a credit risk model — without sharing raw customer data.

### Key Features

| Feature | Detail |
|---|---|
| **Dataset** | UCI German Credit Dataset (1000 samples, 20 features) |
| **Model** | MLP with BatchNorm, Dropout, He initialization |
| **FL Algorithm** | FedAvg (McMahan et al., 2017) |
| **Partitioning** | IID + Non-IID (Dirichlet) |
| **DC Analysis** | Round timing, comm size, straggler simulation |
| **Plots** | 9 publication-quality visualizations |

---

## Project Structure

```
federated-credit-risk/
├── config.py                   # All hyperparameters and paths
├── utils.py                    # Logging, seeds, weight utils, timers
├── train_centralized.py        # Centralized baseline training
├── train_federated.py          # Full FL pipeline entry point
├── evaluation.py               # Metrics: Acc, F1, ROC-AUC, CM
├── plots.py                    # 9 visualization plots
│
├── data/
│   ├── loader.py               # Dataset download, preprocessing, normalization
│   └── partitioner.py          # IID + Non-IID Dirichlet partitioning
│
├── models/
│   └── mlp.py                  # CreditMLP: configurable MLP model
│
├── federated/
│   ├── client.py               # FederatedClient: local training & weight sharing
│   ├── server.py               # FederatedServer: round orchestration
│   └── aggregator.py           # FedAvg: weighted model aggregation
│
└── outputs/
    ├── models/                 # Saved .pth model files
    ├── plots/                  # PNG plots
    └── logs/                   # Training logs + JSON metrics
```

---

## Installation

```bash
pip install torch numpy pandas scikit-learn matplotlib seaborn requests
```

---

## Usage

### Run Full Pipeline (IID)
```bash
python train_federated.py
```

### Run with Non-IID Partitioning
```bash
python train_federated.py --noniid
```

### Run Scalability Analysis
```bash
python train_federated.py --scalability
```

### Run Only Centralized Baseline
```bash
python train_centralized.py
```

---

## Federated Averaging (FedAvg) — Mathematical Foundation

### Algorithm (McMahan et al., 2017)

```
INITIALIZE global model w₀

FOR round r = 1, 2, ..., R:
    SELECT subset of K clients (fraction C)
    BROADCAST global weights wᵣ to selected clients

    FOR each client k IN PARALLEL:
        wₖ ← LocalTraining(wᵣ, local_data_k, E epochs)

    SERVER AGGREGATES (weighted average):
        wᵣ₊₁ = Σₖ (nₖ / n) · wₖ

    where:
        nₖ = number of training samples at client k
        n  = Σₖ nₖ = total training samples
```

**Key Properties:**
- `E=1` local epoch → equivalent to FedSGD (gradient averaging)
- `E>1` local epochs → more computation per round, fewer rounds needed
- Weighted average ensures clients with more data have proportional influence

### Non-IID Data Challenge

In real federated deployments, clients (banks) have heterogeneous data:
- Different customer demographics
- Regional credit patterns
- Industry-specific loan portfolios

We model this using **Dirichlet distribution** Dir(α):
- Each class c has proportions `p_c ~ Dir(α)` across clients
- **Small α (0.1–0.5):** Highly skewed — each client sees mostly one class
- **Large α (>10):** Near-IID — balanced class distribution

**Non-IID affects FedAvg by:**
1. Slowing convergence (more rounds needed)
2. Increasing client weight divergence
3. Potential "client drift" where local models move away from global optimum
4. Higher variance in per-client performance

> Reference: Li et al. (2020) — *Federated Optimization in Heterogeneous Networks* (FedProx)

---

## Model Architecture

```
Input [D]  →  Linear(D→128) → BN → ReLU → Dropout(0.3)
           →  Linear(128→64) → BN → ReLU → Dropout(0.3)
           →  Linear(64→32)  → BN → ReLU → Dropout(0.3)
           →  Linear(32→1)
           →  BCEWithLogitsLoss (training) / Sigmoid (inference)
```

**Regularization:**
- **L2 weight decay** (λ=1e-4): penalizes large weights
- **Dropout** (p=0.3): reduces co-adaptation
- **Batch Normalization**: reduces internal covariate shift
- **Gradient Clipping** (max_norm=1.0): prevents exploding gradients

---

## Distributed Computing Properties

| Property | Value |
|---|---|
| Communication rounds | 30 |
| Clients | 5 (configurable) |
| Local epochs per round | 3 |
| Model size per transmission | ~15 KB |
| Total communication (est.) | ~4.5 MB |
| Straggler simulation | 20% of clients per round |

### Communication Efficiency

FedAvg communicates **only model weights** (not raw data):
- Upload: client sends updated weights (nₖ/n weighted contribution)
- Download: server broadcasts current global weights
- Total per round = 2 × model_size × num_clients

This is vastly more communication-efficient than collecting raw data centrally while preserving data privacy.

---

## Outputs

| File | Description |
|---|---|
| `outputs/models/centralized_model.pth` | Best centralized model |
| `outputs/models/federated_model.pth` | Final global federated model |
| `outputs/plots/fl_accuracy_vs_rounds.png` | FL convergence vs centralized |
| `outputs/plots/loss_vs_rounds.png` | Loss comparison curves |
| `outputs/plots/centralized_vs_federated_metrics.png` | Full metric comparison |
| `outputs/plots/round_timing.png` | Per-round timing with stragglers |
| `outputs/plots/confusion_matrices.png` | Side-by-side confusion matrices |
| `outputs/plots/roc_curves.png` | ROC curves for both models |
| `outputs/plots/partition_distribution.png` | IID vs Non-IID data distribution |
| `outputs/plots/centralized_training_curves.png` | Centralized training curves |
| `outputs/plots/weight_divergence.png` | Client weight divergence per round |

---

## Configuration

Edit `config.py` to change:

```python
FL_CONFIG = {
    "num_clients": 5,       # Number of bank clients
    "num_rounds": 30,       # Communication rounds
    "local_epochs": 3,      # Local training epochs per round
    "iid": True,            # IID vs Non-IID
    "non_iid_alpha": 0.5,   # Dirichlet concentration
    "simulate_stragglers": True,
    "straggler_fraction": 0.2,
}
```

---

## References

1. **McMahan et al. (2017)** — Communication-Efficient Learning of Deep Networks from Decentralized Data. *AISTATS 2017*

2. **Li et al. (2020)** — Federated Optimization in Heterogeneous Networks. *ICLR 2020*

3. **Konečný et al. (2016)** — Federated Learning: Strategies for Improving Communication Efficiency

4. **German Credit Dataset** — Statlog (German Credit Data), UCI Machine Learning Repository

---

## Academic Discussion

### Why Federated Learning for Credit Risk?

Banks are legally prohibited from sharing customer financial data (GDPR, PSD2, CCPA). Yet collaborative ML could improve fraud detection and risk assessment across institutions. FedAvg enables:

- **Privacy by design**: No raw data leaves the bank
- **Regulatory compliance**: GDPR Article 25 — data minimization
- **Model quality**: More diverse training signal than any single bank
- **Competitive advantage**: Banks improve without revealing customer bases

### Limitations

- FedAvg assumes synchronous clients (all respond each round)
- Communication cost grows linearly with model size
- Non-IID data can cause convergence instability
- No formal differential privacy guarantees in this implementation
