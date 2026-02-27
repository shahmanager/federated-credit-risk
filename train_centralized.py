"""
train_centralized.py — Centralized Baseline Training
=====================================================
Trains the CreditMLP model on the FULL combined dataset (no federation).
This serves as the performance upper-bound baseline for comparison with
the federated model.

Usage:
    python train_centralized.py

Outputs:
    - outputs/models/centralized_model.pth
    - outputs/logs/centralized_training.log
    - Training history (loss/accuracy) stored for plot generation
"""

import os
import sys
import json
import time
import logging
import numpy as np
import torch

# Ensure project root is in path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import (
    MODEL_DIR, LOG_DIR, RANDOM_SEED,
    MODEL_CONFIG, TRAIN_CONFIG, FL_CONFIG
)
from data.loader import load_credit_data
from data.partitioner import partition_data
from models.mlp import build_model, get_loss_fn, get_optimizer
from evaluation import evaluate_model
from utils import setup_logger, set_seed, MetricsTracker, Timer, print_section


def train_centralized(config: dict = None) -> dict:
    """
    Train CreditMLP centrally on all training data.

    Returns:
        dict with 'model', 'metrics', 'history', 'input_dim'
    """
    if config is None:
        config = TRAIN_CONFIG

    # Setup
    log_file = os.path.join(LOG_DIR, "centralized_training.log")
    logger = setup_logger("train_centralized", log_file)
    set_seed(RANDOM_SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print_section("CENTRALIZED BASELINE TRAINING")
    logger.info(f"Device: {device}")
    logger.info(f"Config: {config}")

    # ── Load Data ────────────────────────────────────────────
    logger.info("Loading and preprocessing German Credit Dataset...")
    (X_train, X_test, y_train, y_test,
     train_loader, test_loader, input_dim) = load_credit_data(config)

    # Also create IID and Non-IID partition stats for distribution plots
    logger.info("Generating partition statistics for visualization...")
    _, _, iid_stats = partition_data(
        X_train, y_train,
        num_clients=FL_CONFIG["num_clients"],
        iid=True,
        seed=RANDOM_SEED
    )
    _, _, noniid_stats = partition_data(
        X_train, y_train,
        num_clients=FL_CONFIG["num_clients"],
        iid=False,
        alpha=FL_CONFIG["non_iid_alpha"],
        seed=RANDOM_SEED
    )

    # ── Build Model ───────────────────────────────────────────
    model = build_model(input_dim, MODEL_CONFIG).to(device)
    optimizer = get_optimizer(
        model,
        lr=config["learning_rate"],
        weight_decay=config["weight_decay"],
        optimizer_name=config.get("optimizer", "adam")
    )

    # Handle class imbalance via pos_weight
    # pos_weight = n_negative / n_positive
    n_pos = y_train.sum()
    n_neg = len(y_train) - n_pos
    pos_weight = torch.tensor([n_neg / max(n_pos, 1)], dtype=torch.float32).to(device)
    criterion = get_loss_fn(pos_weight=pos_weight)

    # Learning rate scheduler
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", patience=5, factor=0.5
    )

    # ── Training Loop ─────────────────────────────────────────
    history = MetricsTracker()
    epochs = config.get("epochs", 50)
    best_val_loss = float("inf")
    best_model_state = None

    logger.info(f"Starting training: {epochs} epochs, LR={config['learning_rate']}")
    logger.info("-" * 60)

    total_start = time.perf_counter()

    for epoch in range(1, epochs + 1):

        # ── Training Phase ────────────────────────────────────
        model.train()
        train_losses = []
        train_correct = 0
        train_total = 0

        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)

            logits = model(X_batch)
            loss = criterion(logits, y_batch)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            train_losses.append(loss.item())
            preds = (torch.sigmoid(logits) >= 0.5).float()
            train_correct += (preds == y_batch).sum().item()
            train_total += y_batch.size(0)

        train_loss = np.mean(train_losses)
        train_acc = train_correct / train_total

        # ── Validation Phase ──────────────────────────────────
        model.eval()
        val_losses = []
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            for X_batch, y_batch in test_loader:
                X_batch, y_batch = X_batch.to(device), y_batch.to(device)
                logits = model(X_batch)
                loss = criterion(logits, y_batch)
                val_losses.append(loss.item())
                preds = (torch.sigmoid(logits) >= 0.5).float()
                val_correct += (preds == y_batch).sum().item()
                val_total += y_batch.size(0)

        val_loss = np.mean(val_losses)
        val_acc = val_correct / val_total

        # Track metrics
        history.update("train_loss", train_loss)
        history.update("val_loss", val_loss)
        history.update("train_acc", train_acc)
        history.update("val_acc", val_acc)

        scheduler.step(val_loss)

        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_model_state = {k: v.clone() for k, v in model.state_dict().items()}

        # Log every 5 epochs
        if epoch % 5 == 0 or epoch == 1:
            logger.info(
                f"Epoch {epoch:3d}/{epochs} | "
                f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | "
                f"Train Acc: {train_acc:.4f} | Val Acc: {val_acc:.4f}"
            )

    total_time = time.perf_counter() - total_start
    logger.info(f"\nCentralized training complete in {total_time:.2f}s")

    # ── Load Best Model ───────────────────────────────────────
    model.load_state_dict(best_model_state)

    # ── Final Evaluation ──────────────────────────────────────
    print_section("CENTRALIZED MODEL EVALUATION")
    final_metrics = evaluate_model(model, test_loader, threshold=0.5, device=device)

    logger.info(f"Test Accuracy : {final_metrics['accuracy']:.4f}")
    logger.info(f"Test Precision: {final_metrics['precision']:.4f}")
    logger.info(f"Test Recall   : {final_metrics['recall']:.4f}")
    logger.info(f"Test F1       : {final_metrics['f1']:.4f}")
    logger.info(f"Test ROC-AUC  : {final_metrics['roc_auc']:.4f}")

    # ── Save Model ────────────────────────────────────────────
    model_path = os.path.join(MODEL_DIR, "centralized_model.pth")
    torch.save({
        "model_state_dict": model.state_dict(),
        "input_dim": input_dim,
        "model_config": MODEL_CONFIG,
        "metrics": {
            k: v for k, v in final_metrics.items()
            if k not in ["confusion_matrix", "y_true", "y_pred", "y_proba"]
        },
        "history": history.history,
    }, model_path)
    logger.info(f"Model saved: {model_path}")

    # ── Save Partition Stats ──────────────────────────────────
    stats_path = os.path.join(LOG_DIR, "partition_stats.json")
    with open(stats_path, "w") as f:
        json.dump({"iid": iid_stats, "noniid": noniid_stats}, f, indent=2)

    return {
        "model": model,
        "metrics": final_metrics,
        "history": history.history,
        "input_dim": input_dim,
        "iid_stats": iid_stats,
        "noniid_stats": noniid_stats,
        "total_time": total_time,
    }


if __name__ == "__main__":
    result = train_centralized()
    print(f"\n✓ Centralized training complete")
    print(f"  Accuracy : {result['metrics']['accuracy']:.4f}")
    print(f"  F1-Score : {result['metrics']['f1']:.4f}")
    print(f"  ROC-AUC  : {result['metrics']['roc_auc']:.4f}")
