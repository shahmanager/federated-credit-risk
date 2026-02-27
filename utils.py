"""
utils.py — Utility Functions for Federated Credit Risk Analysis
===============================================================
Provides logging, reproducibility, weight serialization, and helper utilities.
"""

import os
import copy
import json
import time
import random
import logging
import numpy as np
from datetime import datetime
from typing import Dict, List, OrderedDict
import torch


# ─────────────────────────────────────────────
# Logger Setup
# ─────────────────────────────────────────────
def setup_logger(name: str, log_file: str = None, level=logging.INFO) -> logging.Logger:
    """Configure a logger with console and optional file handlers."""
    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.handlers.clear()

    fmt = logging.Formatter(
        "[%(asctime)s] [%(name)s] [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )

    # Console handler
    ch = logging.StreamHandler()
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    # File handler
    if log_file:
        fh = logging.FileHandler(log_file)
        fh.setFormatter(fmt)
        logger.addHandler(fh)

    return logger


def get_timestamp() -> str:
    """Return current timestamp string for file naming."""
    return datetime.now().strftime("%Y%m%d_%H%M%S")


# ─────────────────────────────────────────────
# Reproducibility
# ─────────────────────────────────────────────
def set_seed(seed: int = 42):
    """Set random seeds for reproducibility across all libraries."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ─────────────────────────────────────────────
# Model Weight Utilities
# ─────────────────────────────────────────────
def get_model_weights(model: torch.nn.Module) -> OrderedDict:
    """
    Extract model weights as an OrderedDict of numpy arrays.
    Simulates the communication step where a client serializes weights.
    Returns deep-copied weights to prevent in-place mutation.
    """
    return copy.deepcopy(model.state_dict())


def set_model_weights(model: torch.nn.Module, weights: OrderedDict) -> torch.nn.Module:
    """
    Load weights into a model.
    Simulates receiving weights from the server.
    """
    model.load_state_dict(copy.deepcopy(weights))
    return model


def compute_model_size_bytes(model: torch.nn.Module) -> int:
    """
    Compute approximate model size in bytes (simulates communication cost).
    Each parameter is a float32 = 4 bytes.
    """
    total_params = sum(p.numel() for p in model.parameters())
    return total_params * 4  # float32


def compute_model_size_kb(model: torch.nn.Module) -> float:
    """Return model size in KB."""
    return compute_model_size_bytes(model) / 1024


# ─────────────────────────────────────────────
# Straggler Simulation
# ─────────────────────────────────────────────
def simulate_stragglers(client_ids: List[int], straggler_fraction: float) -> List[int]:
    """
    Randomly select a fraction of clients as 'stragglers'.
    Stragglers complete training but with a simulated delay.
    Returns list of straggler client IDs.
    """
    n_stragglers = max(0, int(len(client_ids) * straggler_fraction))
    stragglers = random.sample(client_ids, n_stragglers)
    return stragglers


def simulate_straggler_delay(client_id: int, is_straggler: bool, max_delay: float = 2.0):
    """
    Simulate a straggler delay by sleeping. In a real system, this would
    represent a slow network or compute node.
    """
    if is_straggler:
        delay = random.uniform(0.1, max_delay)
        time.sleep(delay)
        return delay
    return 0.0


# ─────────────────────────────────────────────
# Metrics Logging
# ─────────────────────────────────────────────
class MetricsTracker:
    """Track training metrics across rounds/epochs for plotting."""

    def __init__(self):
        self.history: Dict[str, List] = {}

    def update(self, key: str, value: float):
        if key not in self.history:
            self.history[key] = []
        self.history[key].append(value)

    def get(self, key: str) -> List:
        return self.history.get(key, [])

    def save(self, filepath: str):
        """Save metrics history to JSON."""
        with open(filepath, "w") as f:
            json.dump(self.history, f, indent=2)

    def load(self, filepath: str):
        """Load metrics history from JSON."""
        with open(filepath, "r") as f:
            self.history = json.load(f)


# ─────────────────────────────────────────────
# Timing Utilities
# ─────────────────────────────────────────────
class Timer:
    """Context manager for timing code blocks."""

    def __init__(self, name: str = ""):
        self.name = name
        self.elapsed = 0.0

    def __enter__(self):
        self._start = time.perf_counter()
        return self

    def __exit__(self, *args):
        self.elapsed = time.perf_counter() - self._start

    def __str__(self):
        return f"{self.name}: {self.elapsed:.4f}s"


# ─────────────────────────────────────────────
# Data Utilities
# ─────────────────────────────────────────────
def count_parameters(model: torch.nn.Module) -> int:
    """Count total trainable parameters in a model."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def print_section(title: str, width: int = 60):
    """Print a formatted section header for console output."""
    print("\n" + "═" * width)
    print(f"  {title}")
    print("═" * width)


def log_round_summary(logger, round_num: int, metrics: dict, time_elapsed: float,
                      comm_size_kb: float, num_stragglers: int = 0):
    """Log a formatted summary for each FL communication round."""
    logger.info(
        f"Round {round_num:3d} | "
        f"Loss: {metrics.get('loss', 0):.4f} | "
        f"Acc: {metrics.get('accuracy', 0):.4f} | "
        f"F1: {metrics.get('f1', 0):.4f} | "
        f"Time: {time_elapsed:.2f}s | "
        f"CommSize: {comm_size_kb:.1f}KB | "
        f"Stragglers: {num_stragglers}"
    )
