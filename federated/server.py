"""
federated/server.py — Federated Learning Server
================================================
The server orchestrates the federated learning process:

Round Protocol:
  1. Initialize global model
  2. For round r = 1..R:
       a. Sample a fraction of clients (fraction_fit)
       b. Broadcast global model weights to selected clients
       c. Each client performs local training (E epochs)
       d. Collect client weight updates (w_k, n_k)
       e. Aggregate via FedAvg: w_global = Σ (n_k/n) * w_k
       f. Update global model with aggregated weights
       g. Evaluate global model on test set
       h. Log round metrics + timing

The server module is purely a coordinator — it holds no training data.
All model improvement comes from the aggregated client updates.
"""

import time
import random
import logging
from typing import List, Dict, Tuple, Optional
import torch

from models.mlp import build_model, get_loss_fn
from federated.aggregator import fedavg, compute_weight_divergence
from federated.client import FederatedClient
from utils import (get_model_weights, set_model_weights, compute_model_size_kb,
                   Timer, MetricsTracker, log_round_summary, simulate_stragglers)

logger = logging.getLogger("federated.server")


class FederatedServer:
    """
    Central coordinator for federated learning.

    The server maintains the global model and orchestrates communication
    with clients. It never accesses raw client data.

    Attributes
    ----------
    input_dim : int
        Model input feature dimension.
    model_config : dict
        Model architecture config (shared across all clients).
    fl_config : dict
        Federated learning hyperparameters.
    test_loader : DataLoader
        Held-out test set for global model evaluation.
    device : str
        Computation device.
    """

    def __init__(self,
                 input_dim: int,
                 model_config: dict,
                 fl_config: dict,
                 test_loader,
                 device: str = "cpu"):
        self.input_dim = input_dim
        self.model_config = model_config
        self.fl_config = fl_config
        self.test_loader = test_loader
        self.device = device

        # Initialize global model
        self.global_model = build_model(input_dim, model_config).to(device)
        self.criterion = get_loss_fn()

        # Metrics tracking
        self.metrics = MetricsTracker()
        self.round_times: List[float] = []
        self.comm_sizes_kb: List[float] = []

        model_size = compute_model_size_kb(self.global_model)
        logger.info(
            f"FederatedServer initialized | "
            f"Global model size: {model_size:.2f} KB"
        )

    def get_global_weights(self):
        """Return current global model weights (simulates broadcasting to clients)."""
        return get_model_weights(self.global_model)

    def update_global_model(self, new_weights):
        """Update global model with aggregated weights."""
        self.global_model = set_model_weights(self.global_model, new_weights)

    def evaluate_global_model(self) -> Dict[str, float]:
        """
        Evaluate the global model on the server's test set.
        Returns loss and accuracy.
        """
        self.global_model.eval()
        total_loss = 0.0
        correct = 0
        total = 0

        with torch.no_grad():
            for X_batch, y_batch in self.test_loader:
                X_batch = X_batch.to(self.device)
                y_batch = y_batch.to(self.device)

                logits = self.global_model(X_batch)
                loss = self.criterion(logits, y_batch)
                total_loss += loss.item() * y_batch.size(0)

                preds = (torch.sigmoid(logits) >= 0.5).float()
                correct += (preds == y_batch).sum().item()
                total += y_batch.size(0)

        return {
            "loss": total_loss / total if total > 0 else 0.0,
            "accuracy": correct / total if total > 0 else 0.0,
        }

    def run_round(self, clients: List[FederatedClient],
                  round_num: int) -> Dict:
        """
        Execute one full communication round of FedAvg.

        Steps:
            1. Sample clients (based on fraction_fit)
            2. Broadcast global weights to selected clients
            3. Each client performs local_epochs of training
            4. Collect updates (handling stragglers)
            5. Aggregate via FedAvg
            6. Update global model
            7. Evaluate on test set

        Args:
            clients: List of all available FederatedClient instances.
            round_num: Current round number (1-indexed).

        Returns:
            Dict of round metrics including loss, accuracy, timing, comm size.
        """
        round_start = time.perf_counter()

        # ── Step 1: Client Selection ──────────────────────────
        fraction = self.fl_config.get("fraction_fit", 1.0)
        n_selected = max(1, int(len(clients) * fraction))
        selected_clients = random.sample(clients, n_selected)
        selected_ids = [c.client_id for c in selected_clients]

        # ── Step 2: Identify Stragglers ───────────────────────
        straggler_ids = []
        if self.fl_config.get("simulate_stragglers", False):
            straggler_fraction = self.fl_config.get("straggler_fraction", 0.2)
            straggler_ids = simulate_stragglers(
                selected_ids, straggler_fraction
            )

        logger.info(
            f"Round {round_num}: selected clients={selected_ids}, "
            f"stragglers={straggler_ids}"
        )

        # ── Step 3: Broadcast global model ────────────────────
        global_weights = self.get_global_weights()
        comm_size_kb = compute_model_size_kb(self.global_model)

        # ── Step 4: Local Training ────────────────────────────
        client_updates = []
        local_epochs = self.fl_config.get("local_epochs", 3)

        for client in selected_clients:
            # Send global weights to client
            client.receive_global_model(global_weights)

            # Simulate straggler: still trains but with added delay
            if client.client_id in straggler_ids:
                delay = random.uniform(0.05, 0.3)
                time.sleep(delay)
                logger.debug(
                    f"  Client {client.client_id} is a straggler "
                    f"(delay={delay:.3f}s)"
                )

            # Client trains locally
            updated_weights, n_samples, client_metrics = client.local_train(
                local_epochs=local_epochs
            )

            client_updates.append((updated_weights, n_samples))

        # ── Step 5: FedAvg Aggregation ────────────────────────
        global_weights_new = fedavg(client_updates)

        # Compute weight divergence (Non-IID diagnostic)
        divergence = compute_weight_divergence(client_updates, global_weights_new)

        # ── Step 6: Update global model ───────────────────────
        self.update_global_model(global_weights_new)

        # ── Step 7: Evaluate global model ────────────────────
        eval_metrics = self.evaluate_global_model()

        round_time = time.perf_counter() - round_start

        round_metrics = {
            "round": round_num,
            "loss": eval_metrics["loss"],
            "accuracy": eval_metrics["accuracy"],
            "time_seconds": round_time,
            "comm_size_kb": comm_size_kb,
            "n_clients": len(selected_clients),
            "n_stragglers": len(straggler_ids),
            "weight_divergence_mean": divergence["mean"],
        }

        # Track for plotting
        self.metrics.update("round_loss", eval_metrics["loss"])
        self.metrics.update("round_accuracy", eval_metrics["accuracy"])
        self.metrics.update("round_time", round_time)
        self.round_times.append(round_time)
        self.comm_sizes_kb.append(comm_size_kb * len(selected_clients))  # total comm

        log_round_summary(
            logger, round_num, eval_metrics, round_time,
            comm_size_kb, len(straggler_ids)
        )

        return round_metrics

    def run_federated_training(self, clients: List[FederatedClient]) -> List[Dict]:
        """
        Execute all communication rounds.

        Returns:
            List of per-round metric dicts.
        """
        num_rounds = self.fl_config.get("num_rounds", 20)
        all_round_metrics = []

        logger.info(f"\n{'='*60}")
        logger.info(f"Starting Federated Training: {num_rounds} rounds, "
                    f"{len(clients)} clients, "
                    f"{self.fl_config.get('local_epochs', 3)} local epochs")
        logger.info(f"{'='*60}\n")

        for r in range(1, num_rounds + 1):
            round_metrics = self.run_round(clients, r)
            all_round_metrics.append(round_metrics)

        # Final summary
        final_metrics = self.evaluate_global_model()
        logger.info(f"\n{'='*60}")
        logger.info(f"Federated Training Complete!")
        logger.info(f"Final Accuracy: {final_metrics['accuracy']:.4f}")
        logger.info(f"Final Loss:     {final_metrics['loss']:.4f}")
        logger.info(f"Total Time:     {sum(self.round_times):.2f}s")
        logger.info(
            f"Total Comm:     "
            f"{sum(self.comm_sizes_kb)/1024:.2f} MB"
        )
        logger.info(f"{'='*60}\n")

        return all_round_metrics
