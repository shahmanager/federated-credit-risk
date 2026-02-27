"""
data/partitioner.py — Federated Data Partitioning
===================================================
Simulates multiple bank clients by splitting the training dataset into
N client-specific partitions.

Two partition strategies:

1. IID (Independent and Identically Distributed):
   Data is randomly shuffled and split equally across clients.
   Each client has approximately the same class distribution as the global dataset.

2. Non-IID (Dirichlet-based heterogeneous partitioning):
   Uses a Dirichlet distribution Dir(α) to create heterogeneous splits.
   A small α (e.g., 0.1–0.5) produces highly skewed distributions where
   some clients see mostly one class — mimicking real-world scenarios where
   different banks have different customer demographics.

   Mathematically, for each class c, sample proportions p ~ Dir(α) across
   clients, then assign samples accordingly.

Non-IID Effect:
   When clients have different data distributions, FedAvg convergence slows
   and the global model may exhibit higher variance. This is a well-studied
   challenge in federated learning (Li et al., 2020 — "Federated Optimization
   in Heterogeneous Networks").
"""

import numpy as np
import logging
from typing import List, Tuple, Dict
from torch.utils.data import DataLoader
from data.loader import numpy_to_dataloader

logger = logging.getLogger("data.partitioner")


# ─────────────────────────────────────────────
# IID Partition
# ─────────────────────────────────────────────
def iid_partition(X: np.ndarray, y: np.ndarray,
                  num_clients: int, seed: int = 42) -> List[Tuple[np.ndarray, np.ndarray]]:
    """
    Randomly shuffle and split data into `num_clients` equal-size partitions.
    Preserves approximate class balance across clients.

    Returns:
        List of (X_client, y_client) tuples, one per client.
    """
    rng = np.random.RandomState(seed)
    indices = rng.permutation(len(X))

    client_indices = np.array_split(indices, num_clients)
    partitions = [(X[idx], y[idx]) for idx in client_indices]

    for i, (Xc, yc) in enumerate(partitions):
        logger.info(
            f"  Client {i}: n={len(Xc)}, "
            f"positive_rate={yc.mean():.3f}"
        )

    return partitions


# ─────────────────────────────────────────────
# Non-IID Partition (Dirichlet)
# ─────────────────────────────────────────────
def non_iid_partition(X: np.ndarray, y: np.ndarray,
                       num_clients: int, alpha: float = 0.5,
                       seed: int = 42) -> List[Tuple[np.ndarray, np.ndarray]]:
    """
    Dirichlet-based Non-IID partition.

    For each class label c ∈ {0, 1}:
      1. Sample proportion vector p_c ~ Dir(α) of length num_clients
      2. Assign floor(p_c[k] * |class_c samples|) samples to client k

    Small α → highly skewed (Non-IID extreme)
    Large α → approaches IID

    Args:
        X: Feature matrix [N, D]
        y: Labels [N]
        num_clients: Number of clients
        alpha: Dirichlet concentration parameter
        seed: Random seed

    Returns:
        List of (X_client, y_client) tuples.
    """
    rng = np.random.RandomState(seed)
    classes = np.unique(y)

    # Per-client sample index lists
    client_indices: Dict[int, List[int]] = {k: [] for k in range(num_clients)}

    for c in classes:
        class_indices = np.where(y == c)[0].tolist()
        rng.shuffle(class_indices)

        # Sample Dirichlet proportions for this class
        proportions = rng.dirichlet(alpha=np.ones(num_clients) * alpha)

        # Compute how many samples each client gets from class c
        counts = (proportions * len(class_indices)).astype(int)

        # Fix rounding to ensure all samples are assigned
        remainder = len(class_indices) - counts.sum()
        for i in range(remainder):
            counts[i % num_clients] += 1

        # Distribute
        start = 0
        for k in range(num_clients):
            end = start + counts[k]
            client_indices[k].extend(class_indices[start:end])
            start = end

    # Shuffle each client's indices and build partition
    partitions = []
    for k in range(num_clients):
        idx = client_indices[k]
        rng.shuffle(idx)
        idx = np.array(idx)
        Xc, yc = X[idx], y[idx]
        partitions.append((Xc, yc))

        logger.info(
            f"  Client {k}: n={len(idx)}, "
            f"positive_rate={yc.mean():.3f} "
            f"(Non-IID, α={alpha})"
        )

    return partitions


# ─────────────────────────────────────────────
# Partition Distribution Summary
# ─────────────────────────────────────────────
def get_partition_stats(partitions: List[Tuple[np.ndarray, np.ndarray]]) -> List[Dict]:
    """
    Compute statistics about each client's data partition.
    Returns list of dicts with: client_id, n_samples, pos_rate, neg_rate
    """
    stats = []
    total = sum(len(y) for _, y in partitions)
    for i, (X, y) in enumerate(partitions):
        stats.append({
            "client_id": i,
            "n_samples": len(y),
            "pct_of_total": len(y) / total * 100,
            "positive_rate": float(y.mean()),
            "negative_rate": float(1 - y.mean()),
        })
    return stats


# ─────────────────────────────────────────────
# Partition → DataLoaders
# ─────────────────────────────────────────────
def partitions_to_dataloaders(
        partitions: List[Tuple[np.ndarray, np.ndarray]],
        batch_size: int = 32) -> List[DataLoader]:
    """
    Convert list of (X, y) partitions into PyTorch DataLoaders.
    Each DataLoader represents one federated client's local dataset.
    """
    loaders = []
    for (X, y) in partitions:
        dl = numpy_to_dataloader(X, y, batch_size=batch_size, shuffle=True)
        loaders.append(dl)
    return loaders


# ─────────────────────────────────────────────
# Main Entry Point
# ─────────────────────────────────────────────
def partition_data(X_train: np.ndarray, y_train: np.ndarray,
                   num_clients: int, iid: bool = True,
                   alpha: float = 0.5, batch_size: int = 32,
                   seed: int = 42):
    """
    Full partitioning pipeline.

    Args:
        X_train, y_train: Full training set (numpy)
        num_clients: Number of federated clients
        iid: True for IID, False for Non-IID Dirichlet
        alpha: Dirichlet concentration (only used if not IID)
        batch_size: Batch size for DataLoaders
        seed: Random seed

    Returns:
        partitions (list of (X,y) tuples)
        client_loaders (list of DataLoaders)
        stats (list of dict with partition statistics)
    """
    logger.info(
        f"Partitioning data: num_clients={num_clients}, "
        f"mode={'IID' if iid else f'Non-IID (α={alpha})'}"
    )

    if iid:
        partitions = iid_partition(X_train, y_train, num_clients, seed)
    else:
        partitions = non_iid_partition(X_train, y_train, num_clients, alpha, seed)

    stats = get_partition_stats(partitions)
    client_loaders = partitions_to_dataloaders(partitions, batch_size)

    return partitions, client_loaders, stats
