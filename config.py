"""
config.py — Central Configuration for Federated Credit Risk Analysis Model
==========================================================================
All hyperparameters, paths, and FL settings are defined here.
Modify this file to run different experimental configurations.
"""

import os

# ─────────────────────────────────────────────
# Paths
# ─────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data", "raw")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
PLOT_DIR = os.path.join(OUTPUT_DIR, "plots")
MODEL_DIR = os.path.join(OUTPUT_DIR, "models")
LOG_DIR = os.path.join(OUTPUT_DIR, "logs")

# Auto-create output directories
for d in [DATA_DIR, PLOT_DIR, MODEL_DIR, LOG_DIR]:
    os.makedirs(d, exist_ok=True)

# ─────────────────────────────────────────────
# Dataset Configuration
# ─────────────────────────────────────────────
DATASET_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/"
    "statlog/german/german.data"
)
DATASET_NAME = "german_credit"  # or "uci_credit_default"

# Target column: 1 = Good credit, 2 = Bad credit (binarized to 0/1)
TARGET_COL = "credit_risk"

# Random seed for reproducibility
RANDOM_SEED = 42

# Train/Test split ratio
TEST_SIZE = 0.2

# ─────────────────────────────────────────────
# Model Architecture (MLP)
# ─────────────────────────────────────────────
MODEL_CONFIG = {
    "hidden_layers": [128, 64, 32],   # Hidden layer sizes
    "dropout_rate": 0.3,              # Dropout probability
    "use_batch_norm": True,           # Batch normalization
    "activation": "relu",             # Activation function
    "output_dim": 1,                  # Binary classification
}

# ─────────────────────────────────────────────
# Training Hyperparameters
# ─────────────────────────────────────────────
TRAIN_CONFIG = {
    "learning_rate": 0.001,
    "weight_decay": 1e-4,     # L2 regularization
    "batch_size": 32,
    "epochs": 50,             # Centralized training epochs
    "optimizer": "adam",
}

# ─────────────────────────────────────────────
# Federated Learning Configuration
# ─────────────────────────────────────────────
FL_CONFIG = {
    "num_clients": 5,           # Number of simulated bank clients
    "num_rounds": 30,           # Communication rounds
    "local_epochs": 3,          # Local training epochs per round
    "local_batch_size": 32,
    "local_lr": 0.001,
    "local_weight_decay": 1e-4,
    "fraction_fit": 1.0,        # Fraction of clients to use per round (1.0 = all)
    "iid": True,                # IID vs Non-IID data partitioning
    "non_iid_alpha": 0.5,       # Dirichlet concentration (lower = more skewed)
    # Straggler simulation: fraction of clients that are randomly slow/dropped
    "straggler_fraction": 0.2,  # 20% chance a client is a straggler
    "simulate_stragglers": True,
}

# ─────────────────────────────────────────────
# Evaluation Configuration
# ─────────────────────────────────────────────
EVAL_CONFIG = {
    "threshold": 0.5,           # Decision threshold for binary classification
    "metrics": ["accuracy", "precision", "recall", "f1", "roc_auc"],
}
