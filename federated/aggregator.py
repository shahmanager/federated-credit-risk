"""
federated/aggregator.py — FedAvg Weighted Aggregation
======================================================
Implements the Federated Averaging algorithm (McMahan et al., 2017).

FedAvg Aggregation Rule:
    The global model weights w_global are computed as a weighted average
    of the client model weights, where the weight for each client k is
    proportional to its local dataset size n_k:

        w_global = Σ_{k=1}^{K} (n_k / n) * w_k

    where:
        K = total number of participating clients
        n = Σ n_k = total number of training samples across all clients
        w_k = model weights returned by client k after local training
        n_k = number of training samples at client k

This weighted average ensures that clients with more data have greater
influence on the global model — a critical design choice for fairness
and convergence in heterogeneous settings.

Reference:
    McMahan, B., Moore, E., Ramage, D., Hampson, S., & y Arcas, B. A. (2017).
    Communication-Efficient Learning of Deep Networks from Decentralized Data.
    AISTATS 2017.
"""

import copy
import logging
from typing import List, Tuple, OrderedDict
import torch

logger = logging.getLogger("federated.aggregator")


# ─────────────────────────────────────────────
# FedAvg Core
# ─────────────────────────────────────────────
def fedavg(client_updates: List[Tuple[OrderedDict, int]]) -> OrderedDict:
    """
    Perform Federated Averaging over a list of client weight updates.

    Algorithm:
        1. Compute total sample count: n = Σ n_k
        2. For each layer parameter θ:
               θ_global = Σ_k (n_k / n) * θ_k
        3. Return aggregated weight dictionary

    Args:
        client_updates: List of (state_dict, n_samples) tuples.
                        state_dict: OrderedDict of model weights from client k.
                        n_samples: Number of training samples at client k.

    Returns:
        Aggregated global model state_dict (OrderedDict).
    """
    if not client_updates:
        raise ValueError("No client updates received for aggregation.")

    # Total sample count across all participating clients
    total_samples = sum(n for _, n in client_updates)

    logger.info(
        f"FedAvg: aggregating {len(client_updates)} client(s), "
        f"total samples = {total_samples}"
    )

    # Initialize aggregated weights with zeros (same shape as first client's weights)
    global_weights = copy.deepcopy(client_updates[0][0])
    for key in global_weights:
        global_weights[key] = torch.zeros_like(global_weights[key], dtype=torch.float32)

    # Weighted sum: w_global = Σ (n_k / n) * w_k
    for client_weights, n_k in client_updates:
        # Compute client's contribution weight
        weight_factor = n_k / total_samples

        for key in global_weights:
            # Accumulate weighted parameter tensor
            global_weights[key] += weight_factor * client_weights[key].float()

        logger.debug(
            f"  Client contribution: n_k={n_k}, "
            f"weight_factor={weight_factor:.4f}"
        )

    logger.info("FedAvg aggregation complete.")
    return global_weights


# ─────────────────────────────────────────────
# Aggregation Statistics
# ─────────────────────────────────────────────
def compute_weight_divergence(client_updates: List[Tuple[OrderedDict, int]],
                               global_weights: OrderedDict) -> dict:
    """
    Compute the L2 divergence between each client's weights and the
    aggregated global weights. High divergence indicates Non-IID data.

    divergence_k = ||w_k - w_global||_2

    Returns:
        dict with per-client divergence and mean divergence.
    """
    divergences = []
    for k, (client_weights, _) in enumerate(client_updates):
        total_sq_diff = 0.0
        for key in global_weights:
            diff = (client_weights[key].float() - global_weights[key].float())
            total_sq_diff += diff.pow(2).sum().item()
        div = total_sq_diff ** 0.5
        divergences.append(div)

    return {
        "per_client": divergences,
        "mean": float(sum(divergences) / len(divergences)),
        "max": float(max(divergences)),
    }
