"""
evaluation.py — Model Evaluation and Metrics
=============================================
Computes comprehensive classification metrics for both centralized
and federated models:
  - Accuracy
  - Precision, Recall, F1-score (binary + macro avg)
  - ROC-AUC score
  - Confusion Matrix
  - Per-client evaluation (for federated model)

Also generates the final comparison report between centralized and federated
training, including qualitative discussion of the tradeoffs.
"""

import numpy as np
import logging
from typing import Dict, List, Tuple
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report
)

logger = logging.getLogger("evaluation")


# ─────────────────────────────────────────────
# Core Evaluation Function
# ─────────────────────────────────────────────
def evaluate_model(model: torch.nn.Module,
                   data_loader: DataLoader,
                   threshold: float = 0.5,
                   device: str = "cpu") -> Dict:
    """
    Evaluate a PyTorch model on a DataLoader and compute all metrics.

    Args:
        model: Trained CreditMLP model.
        data_loader: Test/validation DataLoader.
        threshold: Classification decision threshold (default 0.5).
        device: CPU or CUDA.

    Returns:
        Dict with keys: accuracy, precision, recall, f1, roc_auc,
                        confusion_matrix, y_true, y_pred, y_proba
    """
    model.eval()
    all_logits = []
    all_labels = []

    with torch.no_grad():
        for X_batch, y_batch in data_loader:
            X_batch = X_batch.to(device)
            logits = model(X_batch)
            all_logits.append(logits.cpu())
            all_labels.append(y_batch.cpu())

    logits = torch.cat(all_logits, dim=0).squeeze()
    y_true = torch.cat(all_labels, dim=0).squeeze().numpy()
    y_proba = torch.sigmoid(logits).numpy()
    y_pred = (y_proba >= threshold).astype(int)

    # Compute metrics
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)

    try:
        auc = roc_auc_score(y_true, y_proba)
    except Exception:
        auc = 0.0  # In case only one class present

    cm = confusion_matrix(y_true, y_pred)

    return {
        "accuracy": float(acc),
        "precision": float(prec),
        "recall": float(rec),
        "f1": float(f1),
        "roc_auc": float(auc),
        "confusion_matrix": cm,
        "y_true": y_true,
        "y_pred": y_pred,
        "y_proba": y_proba,
        "n_samples": len(y_true),
        "pos_rate_true": float(y_true.mean()),
        "pos_rate_pred": float(y_pred.mean()),
    }


# ─────────────────────────────────────────────
# Per-Client Evaluation
# ─────────────────────────────────────────────
def evaluate_per_client(model: torch.nn.Module,
                         client_loaders: List[DataLoader],
                         threshold: float = 0.5,
                         device: str = "cpu") -> List[Dict]:
    """
    Evaluate the global federated model on each client's local test data.
    Useful for understanding heterogeneity of client performance.
    """
    results = []
    for i, loader in enumerate(client_loaders):
        metrics = evaluate_model(model, loader, threshold, device)
        metrics["client_id"] = i
        results.append(metrics)
        logger.info(
            f"Client {i}: Acc={metrics['accuracy']:.4f} | "
            f"F1={metrics['f1']:.4f} | AUC={metrics['roc_auc']:.4f}"
        )
    return results


# ─────────────────────────────────────────────
# Comparison Report
# ─────────────────────────────────────────────
def print_comparison_report(centralized_metrics: Dict,
                              federated_metrics: Dict,
                              fl_round_metrics: List[Dict] = None):
    """
    Print a formatted comparison between centralized and federated models.
    """
    sep = "═" * 68

    print(f"\n{sep}")
    print(f"  FEDERATED CREDIT RISK ANALYSIS — FINAL EVALUATION REPORT")
    print(f"  Generated: 2026-02-25")
    print(f"{sep}")

    print("\n┌─────────────────────────────────────────────────────────────┐")
    print("│              MODEL COMPARISON: CENTRALIZED vs FEDERATED      │")
    print("├─────────────────┬──────────────────┬───────────────────────┤")
    print("│ Metric          │  Centralized     │  Federated (FedAvg)  │")
    print("├─────────────────┼──────────────────┼───────────────────────┤")

    metrics_list = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    labels = ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]

    for key, label in zip(metrics_list, labels):
        c_val = centralized_metrics.get(key, 0.0)
        f_val = federated_metrics.get(key, 0.0)
        diff = f_val - c_val
        sign = "+" if diff >= 0 else ""
        print(f"│ {label:<15} │  {c_val:.4f}          │  {f_val:.4f} ({sign}{diff:.4f})  │")

    print("└─────────────────┴──────────────────┴───────────────────────┘")

    # Distributed computing summary
    if fl_round_metrics:
        total_time = sum(m["time_seconds"] for m in fl_round_metrics)
        avg_time = total_time / len(fl_round_metrics)
        total_comm = sum(m["comm_size_kb"] for m in fl_round_metrics)

        print(f"\n┌──────────────────────────────────────────────────────────────┐")
        print(f"│          DISTRIBUTED COMPUTING ANALYSIS                       │")
        print(f"├──────────────────────────────────────────────────────────────┤")
        print(f"│ FL Rounds              : {len(fl_round_metrics):<37}│")
        print(f"│ Total FL Train Time    : {total_time:.2f}s{'':<34}│")
        print(f"│ Avg Time per Round     : {avg_time:.3f}s{'':<34}│")
        print(f"│ Total Comm Size (est.) : {total_comm:.1f} KB{'':<32}│")
        print(f"│ Stragglers Simulated   : {self_count_stragglers(fl_round_metrics):<37}│")
        print(f"└──────────────────────────────────────────────────────────────┘")

    # Confusion Matrices
    print("\n── Centralized Model Confusion Matrix ──")
    _print_cm(centralized_metrics["confusion_matrix"])

    print("\n── Federated Model Confusion Matrix ──")
    _print_cm(federated_metrics["confusion_matrix"])

    print(f"\n{sep}")
    print("  Classification Report — Centralized:")
    print(classification_report(
        centralized_metrics["y_true"], centralized_metrics["y_pred"],
        target_names=["Good Credit", "Bad Credit"], zero_division=0
    ))
    print("  Classification Report — Federated:")
    print(classification_report(
        federated_metrics["y_true"], federated_metrics["y_pred"],
        target_names=["Good Credit", "Bad Credit"], zero_division=0
    ))
    print(sep)


def _print_cm(cm: np.ndarray):
    """Pretty-print confusion matrix."""
    print("                 Predicted: Good  Predicted: Bad")
    print(f"  Actual: Good      {cm[0,0]:^10}      {cm[0,1]:^10}")
    print(f"  Actual: Bad       {cm[1,0]:^10}      {cm[1,1]:^10}")


def self_count_stragglers(fl_round_metrics: List[Dict]) -> int:
    """Count total straggler events across all rounds."""
    return sum(m.get("n_stragglers", 0) for m in fl_round_metrics)


# ─────────────────────────────────────────────
# ROC Curve Data
# ─────────────────────────────────────────────
def compute_roc_data(y_true: np.ndarray, y_proba: np.ndarray):
    """Compute FPR, TPR, thresholds for ROC curve plotting."""
    from sklearn.metrics import roc_curve
    fpr, tpr, thresholds = roc_curve(y_true, y_proba)
    auc = roc_auc_score(y_true, y_proba)
    return fpr, tpr, thresholds, auc
