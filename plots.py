"""
plots.py — Visualization Module
================================
Generates all analysis plots for the Federated Credit Risk project.

Plots generated:
  1. Accuracy vs Communication Rounds (FL)
  2. Loss vs Communication Rounds (FL)
  3. Centralized vs Federated Accuracy/Loss Comparison
  4. Per-round Training Time (bar chart)
  5. Confusion Matrix Heatmaps (Centralized + Federated)
  6. ROC Curves (Centralized + Federated)
  7. Non-IID Data Distribution (client class balance)
  8. Weight Divergence per Round

All plots saved as PNG files to OUTPUT_DIR/plots/
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for server environments
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from typing import List, Dict, Optional
import logging

logger = logging.getLogger("plots")

# ─────────────────────────────────────────────
# Plot Style Configuration
# ─────────────────────────────────────────────
STYLE = {
    "figure.facecolor": "#0f1117",
    "axes.facecolor": "#1a1d2e",
    "axes.edgecolor": "#3d4166",
    "axes.labelcolor": "#e0e0e0",
    "axes.titlecolor": "#ffffff",
    "xtick.color": "#a0a0b0",
    "ytick.color": "#a0a0b0",
    "text.color": "#e0e0e0",
    "grid.color": "#2a2d45",
    "grid.linestyle": "--",
    "grid.alpha": 0.5,
    "legend.facecolor": "#1a1d2e",
    "legend.edgecolor": "#3d4166",
    "legend.labelcolor": "#e0e0e0",
    "figure.titlesize": 14,
    "axes.titlesize": 13,
    "axes.labelsize": 11,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
}

# Color palette
C_FEDERATED = "#4fc3f7"   # Light blue for federated
C_CENTRAL = "#ef9a9a"     # Salmon/red for centralized
C_IID = "#81c784"          # Green for IID
C_NONIID = "#ffb74d"       # Orange for Non-IID
C_ACCENT = "#ce93d8"       # Purple accent

PALETTE_CLIENTS = ["#4fc3f7", "#81c784", "#ffb74d", "#ef9a9a", "#ce93d8"]


def _apply_style(fig, ax_list=None):
    """Apply dark theme styling to figure."""
    fig.patch.set_facecolor("#0f1117")
    if ax_list:
        for ax in ax_list:
            ax.set_facecolor("#1a1d2e")
            ax.grid(True, linestyle="--", alpha=0.4, color="#2a2d45")
            ax.tick_params(colors="#a0a0b0")
            for spine in ax.spines.values():
                spine.set_edgecolor("#3d4166")


def save_plot(fig, filename: str, plot_dir: str):
    """Save figure and close."""
    filepath = os.path.join(plot_dir, filename)
    fig.savefig(filepath, dpi=150, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close(fig)
    logger.info(f"Saved plot: {filepath}")
    return filepath


# ─────────────────────────────────────────────
# 1. FL Accuracy vs Rounds
# ─────────────────────────────────────────────
def plot_fl_accuracy(fl_round_metrics: List[Dict],
                      centralized_accuracy: float,
                      plot_dir: str) -> str:
    """Plot federated accuracy over communication rounds vs centralized baseline."""
    rounds = [m["round"] for m in fl_round_metrics]
    fl_acc = [m["accuracy"] for m in fl_round_metrics]

    fig, ax = plt.subplots(figsize=(10, 5))
    _apply_style(fig, [ax])

    ax.plot(rounds, fl_acc, color=C_FEDERATED, linewidth=2,
            marker="o", markersize=4, label="Federated (FedAvg)", zorder=3)
    ax.axhline(y=centralized_accuracy, color=C_CENTRAL, linewidth=2,
               linestyle="--", label=f"Centralized Baseline ({centralized_accuracy:.4f})", zorder=2)

    # Shade convergence region
    ax.fill_between(rounds, fl_acc, alpha=0.15, color=C_FEDERATED)

    ax.set_title("Accuracy vs Communication Rounds — Federated Learning", fontweight="bold")
    ax.set_xlabel("Communication Round")
    ax.set_ylabel("Test Accuracy")
    ax.set_ylim(0, 1.05)
    ax.legend(loc="lower right")
    ax.set_xticks(range(0, max(rounds) + 1, max(1, max(rounds) // 10)))

    # Highlight convergence
    final_fl = fl_acc[-1]
    ax.annotate(f"Final FL: {final_fl:.4f}",
                xy=(rounds[-1], final_fl),
                xytext=(rounds[-1] - len(rounds)//3, final_fl - 0.05),
                color=C_FEDERATED, fontsize=9,
                arrowprops=dict(arrowstyle="->", color=C_FEDERATED, lw=1.5))

    fig.tight_layout()
    return save_plot(fig, "fl_accuracy_vs_rounds.png", plot_dir)


# ─────────────────────────────────────────────
# 2. FL Loss vs Rounds
# ─────────────────────────────────────────────
def plot_fl_loss(fl_round_metrics: List[Dict],
                  centralized_losses: List[float],
                  plot_dir: str) -> str:
    """Plot FL loss per round alongside centralized training loss curve."""
    rounds = [m["round"] for m in fl_round_metrics]
    fl_loss = [m["loss"] for m in fl_round_metrics]

    fig, ax = plt.subplots(figsize=(10, 5))
    _apply_style(fig, [ax])

    ax.plot(rounds, fl_loss, color=C_FEDERATED, linewidth=2,
            marker="o", markersize=4, label="Federated Loss (FedAvg)")

    if centralized_losses:
        central_epochs = list(range(1, len(centralized_losses) + 1))
        # Scale centralized epochs axis to match FL rounds for comparison
        ax.plot(
            np.linspace(1, max(rounds), len(centralized_losses)),
            centralized_losses,
            color=C_CENTRAL, linewidth=2, linestyle="--",
            label="Centralized Loss"
        )

    ax.fill_between(rounds, fl_loss, alpha=0.1, color=C_FEDERATED)
    ax.set_title("Loss vs Communication Rounds — Federated vs Centralized", fontweight="bold")
    ax.set_xlabel("Round / Epoch (scaled)")
    ax.set_ylabel("Binary Cross-Entropy Loss")
    ax.legend()

    fig.tight_layout()
    return save_plot(fig, "loss_vs_rounds.png", plot_dir)


# ─────────────────────────────────────────────
# 3. Centralized vs Federated Metric Comparison
# ─────────────────────────────────────────────
def plot_metric_comparison(centralized_metrics: Dict,
                             federated_metrics: Dict,
                             plot_dir: str) -> str:
    """Bar chart comparing all key metrics between centralized and federated models."""
    metrics = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    labels = ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"]

    c_vals = [centralized_metrics.get(m, 0) for m in metrics]
    f_vals = [federated_metrics.get(m, 0) for m in metrics]

    x = np.arange(len(labels))
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 6))
    _apply_style(fig, [ax])

    bars1 = ax.bar(x - width/2, c_vals, width, label="Centralized",
                   color=C_CENTRAL, alpha=0.85, edgecolor="#0f1117", linewidth=0.5)
    bars2 = ax.bar(x + width/2, f_vals, width, label="Federated (FedAvg)",
                   color=C_FEDERATED, alpha=0.85, edgecolor="#0f1117", linewidth=0.5)

    # Value labels on bars
    for bar in bars1:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f"{bar.get_height():.3f}", ha="center", va="bottom",
                color=C_CENTRAL, fontsize=8, fontweight="bold")
    for bar in bars2:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f"{bar.get_height():.3f}", ha="center", va="bottom",
                color=C_FEDERATED, fontsize=8, fontweight="bold")

    ax.set_title("Centralized vs Federated — All Metrics Comparison", fontweight="bold")
    ax.set_ylabel("Score")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.15)
    ax.legend()

    fig.tight_layout()
    return save_plot(fig, "centralized_vs_federated_metrics.png", plot_dir)


# ─────────────────────────────────────────────
# 4. Per-Round Timing
# ─────────────────────────────────────────────
def plot_round_timing(fl_round_metrics: List[Dict], plot_dir: str) -> str:
    """Bar chart of time per communication round with straggler highlighting."""
    rounds = [m["round"] for m in fl_round_metrics]
    times = [m["time_seconds"] for m in fl_round_metrics]
    straggler_mask = [m.get("n_stragglers", 0) > 0 for m in fl_round_metrics]

    colors = [C_ACCENT if s else C_FEDERATED for s in straggler_mask]

    fig, ax = plt.subplots(figsize=(12, 5))
    _apply_style(fig, [ax])

    ax.bar(rounds, times, color=colors, alpha=0.85, edgecolor="#0f1117", linewidth=0.3)
    ax.axhline(y=np.mean(times), color="#ffb74d", linestyle="--",
               linewidth=1.5, label=f"Mean: {np.mean(times):.3f}s")

    # Legend for straggler
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor=C_FEDERATED, label="Normal Round"),
        Patch(facecolor=C_ACCENT, label="Straggler Round"),
        plt.Line2D([0], [0], color="#ffb74d", linestyle="--", label=f"Mean ({np.mean(times):.3f}s)")
    ]
    ax.legend(handles=legend_elements)

    ax.set_title("Time per Communication Round (Straggler Simulation)", fontweight="bold")
    ax.set_xlabel("Round")
    ax.set_ylabel("Time (seconds)")

    fig.tight_layout()
    return save_plot(fig, "round_timing.png", plot_dir)


# ─────────────────────────────────────────────
# 5. Confusion Matrix Heatmaps
# ─────────────────────────────────────────────
def plot_confusion_matrices(centralized_metrics: Dict,
                             federated_metrics: Dict,
                             plot_dir: str) -> str:
    """Side-by-side confusion matrix heatmaps."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    _apply_style(fig, list(axes))

    cm_data = [
        (centralized_metrics["confusion_matrix"], "Centralized Model", C_CENTRAL),
        (federated_metrics["confusion_matrix"], "Federated Model (FedAvg)", C_FEDERATED),
    ]

    for ax, (cm, title, color) in zip(axes, cm_data):
        # Normalize confusion matrix
        cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)

        # Custom colormap blending dark to color
        cmap = sns.light_palette(color, as_cmap=True)
        sns.heatmap(cm_norm, annot=True, fmt=".2f", cmap=cmap,
                    ax=ax, linewidths=0.5, linecolor="#0f1117",
                    xticklabels=["Good Credit", "Bad Credit"],
                    yticklabels=["Good Credit", "Bad Credit"],
                    cbar_kws={"shrink": 0.8},
                    annot_kws={"size": 12, "weight": "bold"})

        # Add raw counts as secondary annotation
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(j + 0.5, i + 0.72, f"n={cm[i,j]}",
                        ha="center", va="center", fontsize=8, color="#a0a0b0")

        ax.set_title(f"{title}\nConfusion Matrix (Normalized)", color="#ffffff")
        ax.set_xlabel("Predicted Label")
        ax.set_ylabel("True Label")
        ax.set_facecolor("#1a1d2e")

    fig.suptitle("Confusion Matrices — Credit Risk Classification",
                 fontsize=14, fontweight="bold", color="#ffffff", y=1.02)
    fig.tight_layout()
    return save_plot(fig, "confusion_matrices.png", plot_dir)


# ─────────────────────────────────────────────
# 6. ROC Curves
# ─────────────────────────────────────────────
def plot_roc_curves(centralized_metrics: Dict,
                    federated_metrics: Dict,
                    plot_dir: str) -> str:
    """Plot ROC curves for both models on the same axes."""
    from sklearn.metrics import roc_curve, roc_auc_score

    fig, ax = plt.subplots(figsize=(8, 7))
    _apply_style(fig, [ax])

    for metrics, label, color in [
        (centralized_metrics, "Centralized", C_CENTRAL),
        (federated_metrics, "Federated (FedAvg)", C_FEDERATED),
    ]:
        fpr, tpr, _ = roc_curve(metrics["y_true"], metrics["y_proba"])
        auc = metrics["roc_auc"]
        ax.plot(fpr, tpr, color=color, linewidth=2.5,
                label=f"{label} (AUC = {auc:.4f})")
        ax.fill_between(fpr, tpr, alpha=0.08, color=color)

    # Diagonal reference (random classifier)
    ax.plot([0, 1], [0, 1], color="#555577", linestyle="--",
            linewidth=1, label="Random Classifier (AUC = 0.5)")

    ax.set_title("ROC Curves — Centralized vs Federated", fontweight="bold")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1.05])
    ax.legend(loc="lower right")

    fig.tight_layout()
    return save_plot(fig, "roc_curves.png", plot_dir)


# ─────────────────────────────────────────────
# 7. Non-IID Distribution Chart
# ─────────────────────────────────────────────
def plot_partition_distribution(partition_stats: List[Dict],
                                 iid_stats: List[Dict],
                                 plot_dir: str) -> str:
    """Stacked bar chart showing class distribution per client for IID vs Non-IID."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    _apply_style(fig, list(axes))

    for ax, stats, title in [
        (axes[0], iid_stats, "IID Partition"),
        (axes[1], partition_stats, "Non-IID Partition (Dirichlet α=0.5)"),
    ]:
        clients = [f"Client {s['client_id']}" for s in stats]
        neg_rates = [s["negative_rate"] for s in stats]
        pos_rates = [s["positive_rate"] for s in stats]

        x = np.arange(len(clients))
        ax.bar(x, neg_rates, label="Good Credit (0)", color=C_IID, alpha=0.85)
        ax.bar(x, pos_rates, bottom=neg_rates, label="Bad Credit (1)", color=C_NONIID, alpha=0.85)

        # Sample counts on bars
        for i, s in enumerate(stats):
            ax.text(i, 0.5, f"n={s['n_samples']}",
                    ha="center", va="center", color="white", fontsize=9, fontweight="bold")

        ax.set_title(f"Client Data Distribution — {title}", fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(clients, rotation=15)
        ax.set_ylabel("Proportion")
        ax.set_ylim(0, 1.1)
        ax.legend(loc="upper right")

    fig.suptitle("IID vs Non-IID Data Partitioning Across Clients",
                 fontsize=13, fontweight="bold", color="#ffffff")
    fig.tight_layout()
    return save_plot(fig, "partition_distribution.png", plot_dir)


# ─────────────────────────────────────────────
# 8. Centralized Training Curve
# ─────────────────────────────────────────────
def plot_centralized_training(train_losses: List[float],
                               val_losses: List[float],
                               train_accs: List[float],
                               val_accs: List[float],
                               plot_dir: str) -> str:
    """Plot centralized training and validation curves."""
    epochs = list(range(1, len(train_losses) + 1))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    _apply_style(fig, [ax1, ax2])

    # Loss subplot
    ax1.plot(epochs, train_losses, color=C_CENTRAL, linewidth=2, label="Train Loss")
    ax1.plot(epochs, val_losses, color=C_FEDERATED, linewidth=2,
             linestyle="--", label="Val Loss")
    ax1.fill_between(epochs, train_losses, alpha=0.1, color=C_CENTRAL)
    ax1.set_title("Centralized Training — Loss Curve", fontweight="bold")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("BCE Loss")
    ax1.legend()

    # Accuracy subplot
    ax2.plot(epochs, train_accs, color=C_CENTRAL, linewidth=2, label="Train Accuracy")
    ax2.plot(epochs, val_accs, color=C_FEDERATED, linewidth=2,
             linestyle="--", label="Val Accuracy")
    ax2.fill_between(epochs, val_accs, alpha=0.1, color=C_FEDERATED)
    ax2.set_title("Centralized Training — Accuracy Curve", fontweight="bold")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy")
    ax2.set_ylim(0, 1.05)
    ax2.legend()

    fig.suptitle("Centralized Baseline Training Curves",
                 fontsize=13, fontweight="bold", color="#ffffff")
    fig.tight_layout()
    return save_plot(fig, "centralized_training_curves.png", plot_dir)


# ─────────────────────────────────────────────
# 9. Weight Divergence vs Rounds
# ─────────────────────────────────────────────
def plot_weight_divergence(fl_round_metrics: List[Dict], plot_dir: str) -> str:
    """Plot mean client weight divergence from global model per round."""
    rounds = [m["round"] for m in fl_round_metrics]
    divergences = [m.get("weight_divergence_mean", 0.0) for m in fl_round_metrics]

    fig, ax = plt.subplots(figsize=(10, 4))
    _apply_style(fig, [ax])

    ax.plot(rounds, divergences, color=C_ACCENT, linewidth=2, marker="o", markersize=4)
    ax.fill_between(rounds, divergences, alpha=0.15, color=C_ACCENT)
    ax.set_title("Client Weight Divergence from Global Model per Round",
                 fontweight="bold")
    ax.set_xlabel("Communication Round")
    ax.set_ylabel("Mean L2 Divergence ||w_k - w_global||₂")
    ax.annotate(
        "Lower divergence = clients converging\nHigher divergence = Non-IID effect",
        xy=(0.02, 0.85), xycoords="axes fraction",
        color="#a0a0b0", fontsize=8
    )

    fig.tight_layout()
    return save_plot(fig, "weight_divergence.png", plot_dir)


# ─────────────────────────────────────────────
# Generate All Plots
# ─────────────────────────────────────────────
def generate_all_plots(fl_round_metrics: List[Dict],
                        centralized_metrics: Dict,
                        federated_metrics: Dict,
                        centralized_train_history: Dict,
                        partition_stats_noniid: List[Dict],
                        partition_stats_iid: List[Dict],
                        plot_dir: str) -> List[str]:
    """Generate all plots and return list of saved file paths."""
    saved = []

    saved.append(plot_fl_accuracy(
        fl_round_metrics, centralized_metrics["accuracy"], plot_dir
    ))
    saved.append(plot_fl_loss(
        fl_round_metrics,
        centralized_train_history.get("train_loss", []),
        plot_dir
    ))
    saved.append(plot_metric_comparison(
        centralized_metrics, federated_metrics, plot_dir
    ))
    saved.append(plot_round_timing(fl_round_metrics, plot_dir))
    saved.append(plot_confusion_matrices(
        centralized_metrics, federated_metrics, plot_dir
    ))
    saved.append(plot_roc_curves(
        centralized_metrics, federated_metrics, plot_dir
    ))
    saved.append(plot_partition_distribution(
        partition_stats_noniid, partition_stats_iid, plot_dir
    ))
    saved.append(plot_centralized_training(
        centralized_train_history.get("train_loss", []),
        centralized_train_history.get("val_loss", []),
        centralized_train_history.get("train_acc", []),
        centralized_train_history.get("val_acc", []),
        plot_dir
    ))
    saved.append(plot_weight_divergence(fl_round_metrics, plot_dir))

    logger.info(f"Generated {len(saved)} plots in {plot_dir}")
    return saved
