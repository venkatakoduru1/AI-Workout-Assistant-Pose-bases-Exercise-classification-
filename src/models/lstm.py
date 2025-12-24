import torch
import torch.nn as nn


class LSTMClassifier(nn.Module):
    """
    Sequence-to-one classifier.
    Input:  x (B, T, D)
    Output: logits (B, C)
    """
    def __init__(self, input_dim: int, hidden_dim: int, num_layers: int, num_classes: int, dropout: float = 0.2):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=False
        )
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes)
        )

    def forward(self, x):
        # x: (B, T, D)
        out, (h_n, c_n) = self.lstm(x)
        # h_n: (num_layers, B, hidden_dim)
        last = h_n[-1]  # (B, hidden_dim)
        logits = self.head(last)  # (B, C)
        return logits
