"""Full TCIEm6A model for a 41-nt sequence and 24 features plus ORF presence."""
import torch
from torch import nn


class SwapAxes(nn.Module):
    """Switch between position-major and channel-major representations."""
    def forward(self, x):
        return x.transpose(1, 2)


class TCIEm6A(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv_model = nn.Sequential(
            SwapAxes(), nn.Conv1d(6, 64, 3, padding=1),
            nn.Conv1d(64, 64, 5, padding=2), SwapAxes(),
        )
        self.token_emb = nn.Sequential(nn.Linear(6, 39))
        self.genometrans = nn.Sequential(nn.Linear(25, 25))
        self.trans = nn.Sequential(nn.TransformerEncoderLayer(
            d_model=128, nhead=4, dim_feedforward=512, dropout=0.3,
            activation="gelu", batch_first=True, norm_first=True,
        ))
        recurrent = dict(input_size=128, hidden_size=64, num_layers=2,
                         batch_first=True, bidirectional=True, dropout=0.3)
        self.gru = nn.GRU(**recurrent)
        self.lstm = nn.LSTM(**recurrent)
        self.tail = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(128, 32), SwapAxes(), nn.BatchNorm1d(32), SwapAxes(), nn.GELU(),
            nn.Linear(32, 16), SwapAxes(), nn.BatchNorm1d(16), SwapAxes(), nn.GELU(),
            nn.Linear(16, 1),
        )

    def forward(self, sequence, numeric):
        """Return one positive-class probability per site-circRNA pair."""
        if sequence.ndim != 2 or sequence.size(1) != 41 or numeric.shape != (len(sequence), 25):
            raise ValueError("Expected sequence [B, 41] and numeric features [B, 25]")
        bases = nn.functional.one_hot(sequence.long(), num_classes=6).float()
        seq = torch.cat([self.token_emb(bases), self.conv_model(bases)], dim=-1)
        context = numeric[:, None, :].expand(-1, 41, -1).contiguous()
        fused = torch.cat([seq, self.genometrans(context)], dim=-1)
        hidden, _ = self.gru(self.trans(fused))
        hidden, _ = self.lstm(hidden)
        return torch.sigmoid(self.tail(hidden)[:, 20, :]).reshape(-1)
