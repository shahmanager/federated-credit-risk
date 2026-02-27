"""
train_federated.py — Federated Learning Training Script
========================================================
Runs the full FedAvg protocol:
  1. Partition training data among N simulated bank clients
  2. Initialize federated server and clients
  3. Run R communication rounds of FedAvg
  4. Evaluate final global model
  5. Save model, metrics, and generate all plots

Usage:
    python train_federated.py           # Single run (IID)
    python train_federated.py --noniid  # Run with Non-IID partition
    python train_federated.py --scalability  # Run scalability analysis

Outputs:
    - outputs/models/federated_model.pth
    - outputs/plots/*.png (9 plots)
    - outputs/logs/federated_training.log
    - outputs/logs/fl_round_metrics.json
"""

import os
import sys
import json
import argparse
import logging
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import (
    MODEL_DIR, LOG_DIR, PLOT_DIR, RANDOM_SEED,
    MODEL_CONFIG, TRAIN_CONFIG, FL_CONFIG
)
from data.loader import load_credit_data
from data.partitioner import partition_data
from federated.client import FederatedClient
from federated.server import FederatedServer
from evaluation import evaluate_model, evaluate_per_client, print_comparison_report
from plots import generate_all_plots
from utils import setup_logger, set_seed, compute_model_size_kb, print_section
from train_centralized import train_centralized


def run_federated_training(fl_config: dict = None,
                            use_iid: bool = True,
                            logger: logging.Logger = None) -> dict:
    """
    Execute the full federated learning pipeline.

    Args:
        fl_config: FL hyperparameter configuration dict.
        use_iid: Whether to use IID data partitioning.
        logger: Logger instance.

    Returns:
        dict with model, metrics, round_metrics, server, etc.
    """
    if fl_config is None:
        fl_config = FL_CONFIG.copy()

    fl_config["iid"] = use_iid

    if logger is None:
        log_file = os.path.join(LOG_DIR, "federated_training.log")
        logger = setup_logger("train_federated", log_file)

    set_seed(RANDOM_SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    partition_mode = "IID" if use_iid else f"Non-IID (α={fl_config['non_iid_alpha']})"
    print_section(f"FEDERATED TRAINING — {partition_mode}")
    logger.info(f"FL Config: {fl_config}")
    logger.info(f"Device: {device}")

    # ── Load Data ────────────────────────────────────────────
    logger.info("Loading German Credit Dataset...")
    (X_train, X_test, y_train, y_test,
     train_loader_full, test_loader, input_dim) = load_credit_data(TRAIN_CONFIG)

    # ── Partition Data Among Clients ─────────────────────────
    logger.info(f"Partitioning data: {fl_config['num_clients']} clients, "
                f"mode={'IID' if use_iid else 'Non-IID'}")

    partitions, client_loaders, partition_stats = partition_data(
        X_train, y_train,
        num_clients=fl_config["num_clients"],
        iid=use_iid,
        alpha=fl_config.get("non_iid_alpha", 0.5),
        batch_size=fl_config.get("local_batch_size", 32),
        seed=RANDOM_SEED
    )

    # Also get the opposite partition for comparison plot
    _, _, iid_stats = partition_data(
        X_train, y_train,
        num_clients=fl_config["num_clients"],
        iid=True,
        seed=RANDOM_SEED
    )
    _, _, noniid_stats = partition_data(
        X_train, y_train,
        num_clients=fl_config["num_clients"],
        iid=False,
        alpha=fl_config.get("non_iid_alpha", 0.5),
        seed=RANDOM_SEED
    )

    # ── Initialize Clients ────────────────────────────────────
    train_cfg = {
        "local_lr": fl_config.get("local_lr", TRAIN_CONFIG["learning_rate"]),
        "local_weight_decay": fl_config.get("local_weight_decay",
                                             TRAIN_CONFIG["weight_decay"]),
    }

    clients = []
    for i, loader in enumerate(client_loaders):
        client = FederatedClient(
            client_id=i,
            data_loader=loader,
            input_dim=input_dim,
            model_config=MODEL_CONFIG,
            train_config=train_cfg,
            device=device
        )
        clients.append(client)

    logger.info(f"Initialized {len(clients)} clients")
    for c in clients:
        logger.info(f"  Bank {c.client_id}: {c.n_samples} samples")

    # ── Initialize Server ─────────────────────────────────────
    server = FederatedServer(
        input_dim=input_dim,
        model_config=MODEL_CONFIG,
        fl_config=fl_config,
        test_loader=test_loader,
        device=device
    )

    comm_size_kb = compute_model_size_kb(server.global_model)
    logger.info(f"Model size per transmission: {comm_size_kb:.2f} KB")
    logger.info(
        f"Estimated total communication: "
        f"{comm_size_kb * fl_config['num_clients'] * fl_config['num_rounds'] * 2 / 1024:.2f} MB "
        f"(uploads + downloads)"
    )

    # ── Run FedAvg Rounds ─────────────────────────────────────
    all_round_metrics = server.run_federated_training(clients)

    # ── Final Evaluation ──────────────────────────────────────
    print_section("FEDERATED MODEL FINAL EVALUATION")
    federated_metrics = evaluate_model(
        server.global_model, test_loader, threshold=0.5, device=device
    )

    logger.info(f"Fed Accuracy : {federated_metrics['accuracy']:.4f}")
    logger.info(f"Fed Precision: {federated_metrics['precision']:.4f}")
    logger.info(f"Fed Recall   : {federated_metrics['recall']:.4f}")
    logger.info(f"Fed F1       : {federated_metrics['f1']:.4f}")
    logger.info(f"Fed ROC-AUC  : {federated_metrics['roc_auc']:.4f}")

    # Per-client evaluation
    logger.info("Evaluating global model on each client's data...")
    per_client_metrics = evaluate_per_client(
        server.global_model, client_loaders, threshold=0.5, device=device
    )

    # ── Save Federated Model ──────────────────────────────────
    model_path = os.path.join(MODEL_DIR, "federated_model.pth")
    torch.save({
        "model_state_dict": server.global_model.state_dict(),
        "input_dim": input_dim,
        "model_config": MODEL_CONFIG,
        "fl_config": fl_config,
        "metrics": {
            k: v for k, v in federated_metrics.items()
            if k not in ["confusion_matrix", "y_true", "y_pred", "y_proba"]
        },
        "round_metrics": all_round_metrics,
    }, model_path)
    logger.info(f"Federated model saved: {model_path}")

    # Save round metrics JSON
    fl_metrics_path = os.path.join(LOG_DIR, "fl_round_metrics.json")
    with open(fl_metrics_path, "w") as f:
        json.dump(all_round_metrics, f, indent=2)

    return {
        "server": server,
        "model": server.global_model,
        "metrics": federated_metrics,
        "per_client_metrics": per_client_metrics,
        "round_metrics": all_round_metrics,
        "input_dim": input_dim,
        "partition_stats": partition_stats,
        "iid_stats": iid_stats,
        "noniid_stats": noniid_stats,
        "test_loader": test_loader,
    }


def run_scalability_analysis(input_dim: int, X_train, y_train, test_loader, logger):
    """
    Analyze FL performance as number of clients scales from 2 to 10.
    Measures: convergence accuracy and total time per client count.
    """
    print_section("SCALABILITY ANALYSIS")
    results = []
    client_counts = [2, 3, 5, 7, 10]

    for n_clients in client_counts:
        logger.info(f"Running scalability test: {n_clients} clients...")
        set_seed(RANDOM_SEED)

        fl_cfg = FL_CONFIG.copy()
        fl_cfg["num_clients"] = n_clients
        fl_cfg["num_rounds"] = 10  # Fewer rounds for analysis speed

        partitions, client_loaders, _ = partition_data(
            X_train, y_train,
            num_clients=n_clients, iid=True,
            batch_size=fl_cfg.get("local_batch_size", 32),
            seed=RANDOM_SEED
        )

        train_cfg = {
            "local_lr": FL_CONFIG["local_lr"],
            "local_weight_decay": FL_CONFIG["local_weight_decay"],
        }

        clients = [
            FederatedClient(i, loader, input_dim, MODEL_CONFIG, train_cfg)
            for i, loader in enumerate(client_loaders)
        ]

        server = FederatedServer(input_dim, MODEL_CONFIG, fl_cfg, test_loader)
        import time
        t0 = time.perf_counter()
        round_metrics = server.run_federated_training(clients)
        elapsed = time.perf_counter() - t0

        final_metrics = evaluate_model(server.global_model, test_loader)
        results.append({
            "num_clients": n_clients,
            "accuracy": final_metrics["accuracy"],
            "total_time": elapsed,
            "avg_round_time": elapsed / len(round_metrics),
        })
        logger.info(
            f"  n_clients={n_clients}: "
            f"acc={final_metrics['accuracy']:.4f}, "
            f"time={elapsed:.2f}s"
        )

    # Save scalability results
    scalability_path = os.path.join(LOG_DIR, "scalability_results.json")
    with open(scalability_path, "w") as f:
        json.dump(results, f, indent=2)

    logger.info(f"Scalability results saved: {scalability_path}")
    return results


def main():
    """Main entry point — runs centralized + federated training and generates all plots."""
    parser = argparse.ArgumentParser(description="Federated Credit Risk Training")
    parser.add_argument("--noniid", action="store_true",
                        help="Use Non-IID data partitioning")
    parser.add_argument("--scalability", action="store_true",
                        help="Run scalability analysis")
    args = parser.parse_args()

    log_file = os.path.join(LOG_DIR, "full_pipeline.log")
    logger = setup_logger("main", log_file)

    # ══════════════════════════════════════════════════════════
    # Step 1: Centralized Baseline
    # ══════════════════════════════════════════════════════════
    print_section("STEP 1: CENTRALIZED BASELINE TRAINING")
    logger.info("Training centralized baseline model...")
    central_result = train_centralized(TRAIN_CONFIG)
    centralized_metrics = central_result["metrics"]
    centralized_history = central_result["history"]

    # ══════════════════════════════════════════════════════════
    # Step 2: Federated Training (IID)
    # ══════════════════════════════════════════════════════════
    print_section("STEP 2: FEDERATED TRAINING (IID)")
    fed_result = run_federated_training(FL_CONFIG.copy(), use_iid=True, logger=logger)
    federated_metrics = fed_result["metrics"]
    fl_round_metrics = fed_result["round_metrics"]

    # Optionally also run Non-IID
    if args.noniid:
        print_section("STEP 2b: FEDERATED TRAINING (Non-IID)")
        fed_noniid = run_federated_training(
            FL_CONFIG.copy(), use_iid=False, logger=logger
        )

    # ══════════════════════════════════════════════════════════
    # Step 3: Scalability Analysis (optional)
    # ══════════════════════════════════════════════════════════
    if args.scalability:
        (X_train, X_test, y_train, y_test, _, test_loader, input_dim) = \
            load_credit_data(TRAIN_CONFIG)
        run_scalability_analysis(
            input_dim, X_train, y_train, test_loader, logger
        )

    # ══════════════════════════════════════════════════════════
    # Step 4: Comparison Report
    # ══════════════════════════════════════════════════════════
    print_comparison_report(
        centralized_metrics=centralized_metrics,
        federated_metrics=federated_metrics,
        fl_round_metrics=fl_round_metrics,
    )

    # ══════════════════════════════════════════════════════════
    # Step 5: Generate All Plots
    # ══════════════════════════════════════════════════════════
    print_section("STEP 5: GENERATING PLOTS")
    logger.info("Generating all visualization plots...")

    saved_plots = generate_all_plots(
        fl_round_metrics=fl_round_metrics,
        centralized_metrics=centralized_metrics,
        federated_metrics=federated_metrics,
        centralized_train_history=centralized_history,
        partition_stats_noniid=fed_result["noniid_stats"],
        partition_stats_iid=fed_result["iid_stats"],
        plot_dir=PLOT_DIR
    )

    print_section("PIPELINE COMPLETE")
    print(f"  ✓ Plots saved ({len(saved_plots)} files):")
    for p in saved_plots:
        print(f"    → {p}")
    print(f"\n  CENTRALIZED → Acc: {centralized_metrics['accuracy']:.4f} | "
          f"F1: {centralized_metrics['f1']:.4f} | "
          f"AUC: {centralized_metrics['roc_auc']:.4f}")
    print(f"  FEDERATED   → Acc: {federated_metrics['accuracy']:.4f} | "
          f"F1: {federated_metrics['f1']:.4f} | "
          f"AUC: {federated_metrics['roc_auc']:.4f}")

    gap = federated_metrics['accuracy'] - centralized_metrics['accuracy']
    print(f"\n  Accuracy gap (Fed - Central): {gap:+.4f}")
    print(f"  FL rounds to convergence: {len(fl_round_metrics)}")
    print()


if __name__ == "__main__":
    main()
