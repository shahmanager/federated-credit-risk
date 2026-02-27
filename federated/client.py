"""
federated/client.py — Federated Learning Client
================================================
Simulates a bank client in the federated learning framework.

Each client:
  1. Receives a copy of the global model weights from the server
  2. Trains the model on its LOCAL dataset for E epochs (local SGD)
  3. Returns the updated weights (NOT the raw data) to the server

Communication Simulation:
  In a real FL deployment, model weights would be serialized (e.g., protobuf)
  and transmitted over a secure channel. Here, we use Python function calls
  to simulate this, while maintaining the same structural interface.

Privacy Note:
  Only model gradients/weights are shared — never raw customer data.
  This is the core privacy guarantee of federated learning.
"""

import time
import logging
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from typing import Tuple, OrderedDict, Dict

from models.mlp import build_model, get_loss_fn, get_optimizer
from utils import get_model_weights, set_model_weights, Timer

logger = logging.getLogger("federated.client")


class FederatedClient:
    """
    Simulates a bank participating in federated learning.

    Each client holds a private dataset and performs local model training.
    The client never sends raw data — only model weight updates.

    Attributes
    ----------
    client_id : int
        Unique identifier for this client (bank).
    data_loader : DataLoader
        Client's local dataset (private).
    n_samples : int
        Number of training samples at this client.
    model_config : dict
        Model architecture configuration.
    train_config : dict
        Local training hyperparameters.
    device : str
        Device to train on ('cpu' or 'cuda').
    """

    def __init__(self,
                 client_id: int,
                 data_loader: DataLoader,
                 input_dim: int,
                 model_config: dict,
                 train_config: dict,
                 device: str = "cpu"):
        self.client_id = client_id
        self.data_loader = data_loader
        self.input_dim = input_dim
        self.model_config = model_config
        self.train_config = train_config
        self.device = device

        # Count local samples
        self.n_samples = sum(len(batch[0]) for batch in data_loader)

        # Local model (will be updated each round with global weights)
        self.model = build_model(input_dim, model_config).to(device)

        logger.info(
            f"Client {client_id} initialized: "
            f"n_samples={self.n_samples}, device={device}"
        )

    def receive_global_model(self, global_weights: OrderedDict):
        """
        Simulate receiving the global model from the server.
        Loads global weights into the local model.

        In a real system: deserialize weights from network packet.
        """
        self.model = set_model_weights(self.model, global_weights)
        self.model.to(self.device)

    def local_train(self, local_epochs: int) -> Tuple[OrderedDict, int, Dict]:
        """
        Perform local training for `local_epochs` epochs on private data.

        Algorithm:
            For each epoch e in 1..E:
                For each mini-batch (x, y) in local_data:
                    z = model(x)                    # forward pass
                    loss = BCE(z, y) + λ||w||²      # loss + L2 reg
                    ∇w = backprop(loss)             # compute gradients
                    w ← w - η * ∇w                  # gradient descent step

        Args:
            local_epochs: Number of local training epochs (E in FedAvg paper)

        Returns:
            updated_weights: State dict after local training (w_k)
            n_samples: Local dataset size (n_k) for weighted aggregation
            metrics: Dict with local loss and accuracy
        """
        self.model.train()

        optimizer = get_optimizer(
            self.model,
            lr=self.train_config.get("local_lr", 0.001),
            weight_decay=self.train_config.get("local_weight_decay", 1e-4),
            optimizer_name="adam"
        )
        criterion = get_loss_fn()

        epoch_losses = []
        epoch_accs = []

        for epoch in range(local_epochs):
            batch_losses = []
            correct = 0
            total = 0

            for X_batch, y_batch in self.data_loader:
                X_batch = X_batch.to(self.device)
                y_batch = y_batch.to(self.device)

                # Forward pass
                logits = self.model(X_batch)
                loss = criterion(logits, y_batch)

                # Backward pass
                optimizer.zero_grad()
                loss.backward()

                # Gradient clipping (prevents exploding gradients in FL)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)

                optimizer.step()

                batch_losses.append(loss.item())

                # Compute batch accuracy
                preds = (torch.sigmoid(logits) >= 0.5).float()
                correct += (preds == y_batch).sum().item()
                total += y_batch.size(0)

            epoch_loss = np.mean(batch_losses)
            epoch_acc = correct / total if total > 0 else 0.0
            epoch_losses.append(epoch_loss)
            epoch_accs.append(epoch_acc)

        # Return updated local model weights
        updated_weights = get_model_weights(self.model)

        metrics = {
            "loss": float(np.mean(epoch_losses)),
            "accuracy": float(np.mean(epoch_accs)),
            "final_epoch_loss": float(epoch_losses[-1]),
        }

        logger.debug(
            f"Client {self.client_id} trained {local_epochs} epochs | "
            f"Loss: {metrics['loss']:.4f} | Acc: {metrics['accuracy']:.4f}"
        )

        return updated_weights, self.n_samples, metrics

    def get_sample_count(self) -> int:
        """Return number of local training samples."""
        return self.n_samples
