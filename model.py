"""
model.py — Hybrid Neural Network for Grid Stress Event Prediction.

Architecture:
  The model uses a hybrid neural network with two parallel branches designed
  to handle mixed sequential and tabular data
"""

import torch
import torch.nn as nn

import config


class RNNBranch(nn.Module):
    """
    Recurrent branch that encodes a short window of recent hourly electricity
    demand using a stacked GRU (Gated Recurrent Unit).

    Input shape:  (batch, seq_len, 1)   — univariate demand time series
    Output shape: (batch, hidden_size)  — final hidden state used as embedding
    """

    def __init__(
        self,
        input_size: int = config.RNN_INPUT_SIZE,
        hidden_size: int = config.RNN_HIDDEN_SIZE,
        num_layers: int = config.RNN_NUM_LAYERS,
        dropout: float = config.RNN_DROPOUT,
    ):
        super().__init__()
        self.gru = nn.GRU(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x : (batch, seq_len, 1)

        Returns
        -------
        (batch, hidden_size) — the GRU's final hidden state from the last layer
        """
        # output: (batch, seq_len, hidden_size)
        # h_n:    (num_layers, batch, hidden_size)
        _, h_n = self.gru(x)

        # Return the hidden state from the last GRU layer
        return h_n[-1]  # (batch, hidden_size)


class FCBranch(nn.Module):
    """
    Fully-connected branch that processes static/tabular features: weather
    variables (temperature, humidity) and calendar features (cyclical hour,
    day-of-week, month encodings, weekend flag).

    Input shape:  (batch, num_tabular_features)
    Output shape: (batch, last_hidden_size)
    """

    def __init__(
        self,
        input_size: int = len(config.TABULAR_FEATURES),
        hidden_sizes: list = None,
        dropout: float = config.FC_DROPOUT,
    ):
        super().__init__()
        if hidden_sizes is None:
            hidden_sizes = config.FC_HIDDEN_SIZES

        layers = []
        prev_size = input_size
        for h in hidden_sizes:
            layers.extend([
                nn.Linear(prev_size, h),
                nn.BatchNorm1d(h),
                nn.ReLU(),
                nn.Dropout(dropout),
            ])
            prev_size = h

        self.network = nn.Sequential(*layers)
        self.output_size = prev_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x : (batch, num_tabular_features)

        Returns
        -------
        (batch, last_hidden_size)
        """
        return self.network(x)


class FusionHead(nn.Module):
    """
    Fusion head that concatenates the RNN and FC branch outputs, passes
    them through additional dense layers, and produces a single probability
    via sigmoid activation.

    Input:  concatenation of RNN output (hidden_size) + FC output (fc_out_size)
    Output: (batch, 1) — probability of grid stress event
    """

    def __init__(
        self,
        rnn_out_size: int = config.RNN_HIDDEN_SIZE,
        fc_out_size: int = None,
        hidden_sizes: list = None,
        dropout: float = config.FUSION_DROPOUT,
    ):
        super().__init__()
        if fc_out_size is None:
            fc_out_size = config.FC_HIDDEN_SIZES[-1]
        if hidden_sizes is None:
            hidden_sizes = config.FUSION_HIDDEN_SIZES

        input_size = rnn_out_size + fc_out_size
        layers = []
        prev_size = input_size
        for h in hidden_sizes:
            layers.extend([
                nn.Linear(prev_size, h),
                nn.BatchNorm1d(h),
                nn.ReLU(),
                nn.Dropout(dropout),
            ])
            prev_size = h

        # Final output layer — single logit (use BCEWithLogitsLoss for training)
        layers.append(nn.Linear(prev_size, 1))
        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x : (batch, rnn_out_size + fc_out_size)

        Returns
        -------
        (batch, 1) — raw logits (apply sigmoid externally or use BCEWithLogitsLoss)
        """
        return self.network(x)


class HybridGridStressModel(nn.Module):
    """
    Complete hybrid neural network combining the RNN branch (temporal demand
    patterns) and FC branch (weather + calendar features) through a fusion
    head to predict grid stress event probability.

    This architecture is designed to:
      - Capture short-term temporal dependencies in electricity demand via GRU
      - Incorporate exogenous weather and cyclical calendar signals via MLP
      - Fuse both representations for joint prediction
    """

    def __init__(self):
        super().__init__()

        self.rnn_branch = RNNBranch()
        self.fc_branch = FCBranch()
        self.fusion_head = FusionHead(
            rnn_out_size=config.RNN_HIDDEN_SIZE,
            fc_out_size=self.fc_branch.output_size,
        )

    def forward(
        self, demand_seq: torch.Tensor, tabular_features: torch.Tensor
    ) -> torch.Tensor:
        """
        Parameters
        ----------
        demand_seq       : (batch, seq_len, 1)            — recent demand window
        tabular_features : (batch, num_tabular_features)   — weather + calendar

        Returns
        -------
        (batch, 1) — logits for P(stress_event)
        """
        rnn_out = self.rnn_branch(demand_seq)          # (batch, hidden_size)
        fc_out = self.fc_branch(tabular_features)      # (batch, fc_out_size)
        fused = torch.cat([rnn_out, fc_out], dim=1)    # (batch, hidden + fc_out)
        logits = self.fusion_head(fused)               # (batch, 1)
        return logits

    def predict_proba(
        self, demand_seq: torch.Tensor, tabular_features: torch.Tensor
    ) -> torch.Tensor:
        """Convenience method: returns probabilities instead of raw logits."""
        logits = self.forward(demand_seq, tabular_features)
        return torch.sigmoid(logits)

    def count_parameters(self) -> int:
        """Return total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
