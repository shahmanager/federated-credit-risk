"""
models/mlp.py — Multi-Layer Perceptron for Binary Credit Risk Classification
=============================================================================
Architecture:
  Input layer  → hidden[0] → BN → ReLU → Dropout
               → hidden[1] → BN → ReLU → Dropout
               → ...
               → Output (1 neuron, sigmoid)

Loss: Binary Cross-Entropy (BCEWithLogitsLoss — numerically stable)
Regularization: L2 weight decay via optimizer parameter

The same model class is used for both centralized and federated training.
Model weights are shared via state_dict() to simulate the FL communication round.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List
import logging

logger = logging.getLogger("models.mlp")


# ─────────────────────────────────────────────
# MLP Model
# ─────────────────────────────────────────────
class CreditMLP(nn.Module):
    """
    Multi-Layer Perceptron for Credit Risk Binary Classification.

    Parameters
    ----------
    input_dim : int
        Number of input features (varies with one-hot encoding).
    hidden_layers : list of int
        Sizes of hidden layers, e.g. [128, 64, 32].
    dropout_rate : float
        Dropout probability applied after each hidden layer (default 0.3).
    use_batch_norm : bool
        Whether to apply BatchNorm1d after each hidden layer (default True).
    """

    def __init__(self,
                 input_dim: int,
                 hidden_layers: List[int] = [128, 64, 32],
                 dropout_rate: float = 0.3,
                 use_batch_norm: bool = True):
        super(CreditMLP, self).__init__()

        self.input_dim = input_dim
        self.hidden_layers = hidden_layers
        self.dropout_rate = dropout_rate
        self.use_batch_norm = use_batch_norm

        # Build layers dynamically
        layers = []
        in_dim = input_dim

        for i, h_dim in enumerate(hidden_layers):
            # Linear transformation: z = W·x + b
            layers.append(nn.Linear(in_dim, h_dim))

            # Batch normalization: normalizes activations within batch
            # Reduces internal covariate shift, accelerates convergence
            if use_batch_norm:
                layers.append(nn.BatchNorm1d(h_dim))

            # ReLU activation: f(x) = max(0, x)
            layers.append(nn.ReLU(inplace=True))

            # Dropout regularization: randomly zeros neurons during training
            # Prevents co-adaptation of neurons, reduces overfitting
            layers.append(nn.Dropout(p=dropout_rate))

            in_dim = h_dim

        # Output layer: single neuron (binary classification)
        # We return raw logits (no sigmoid here) — used with BCEWithLogitsLoss
        layers.append(nn.Linear(in_dim, 1))

        self.network = nn.Sequential(*layers)

        # Initialize weights with Kaiming (He) initialization
        self._init_weights()

        total_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        logger.info(
            f"CreditMLP initialized: input_dim={input_dim}, "
            f"hidden={hidden_layers}, dropout={dropout_rate}, "
            f"batch_norm={use_batch_norm}, params={total_params:,}"
        )

    def _init_weights(self):
        """
        Apply Kaiming (He) initialization to linear layers.
        Recommended for layers followed by ReLU activation.
        Ensures variance is preserved through deep layers.
        """
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.kaiming_normal_(module.weight, mode="fan_out",
                                         nonlinearity="relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x: Input tensor [batch_size, input_dim]

        Returns:
            logits: Raw output [batch_size, 1] (apply sigmoid for probabilities)
        """
        return self.network(x)

    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """Return probabilities (sigmoid of logits)."""
        with torch.no_grad():
            logits = self.forward(x)
            return torch.sigmoid(logits)

    def predict(self, x: torch.Tensor, threshold: float = 0.5) -> torch.Tensor:
        """Return binary predictions."""
        proba = self.predict_proba(x)
        return (proba >= threshold).float()


# ─────────────────────────────────────────────
# Model Factory
# ─────────────────────────────────────────────
def build_model(input_dim: int, model_config: dict) -> CreditMLP:
    """
    Instantiate a CreditMLP from configuration dict.
    Ensures consistent model creation across centralized and federated training.
    """
    model = CreditMLP(
        input_dim=input_dim,
        hidden_layers=model_config.get("hidden_layers", [128, 64, 32]),
        dropout_rate=model_config.get("dropout_rate", 0.3),
        use_batch_norm=model_config.get("use_batch_norm", True),
    )
    return model


# ─────────────────────────────────────────────
# Loss Function
# ─────────────────────────────────────────────
def get_loss_fn(pos_weight: torch.Tensor = None) -> nn.Module:
    """
    Binary Cross-Entropy with Logits Loss.

    BCE(y, p) = -[y * log(σ(z)) + (1-y) * log(1 - σ(z))]

    BCEWithLogitsLoss is numerically stable as it combines sigmoid + BCE
    using the log-sum-exp trick.

    pos_weight: optional tensor to handle class imbalance.
                pos_weight = n_negative / n_positive
    """
    return nn.BCEWithLogitsLoss(pos_weight=pos_weight)


# ─────────────────────────────────────────────
# Optimizer Factory
# ─────────────────────────────────────────────
def get_optimizer(model: nn.Module, lr: float = 0.001,
                  weight_decay: float = 1e-4,
                  optimizer_name: str = "adam") -> torch.optim.Optimizer:
    """
    Create optimizer with L2 regularization (weight_decay).

    L2 regularization adds λ||w||² to the loss, penalizing large weights.
    In Adam, this is implemented as weight decay: w ← w - lr * (grad + λ*w)
    """
    if optimizer_name.lower() == "adam":
        return torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    elif optimizer_name.lower() == "sgd":
        return torch.optim.SGD(model.parameters(), lr=lr,
                                weight_decay=weight_decay, momentum=0.9)
    else:
        raise ValueError(f"Unknown optimizer: {optimizer_name}")
