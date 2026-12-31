import sys
import torch
import torch.nn as nn


class ProteinSSModel(nn.Module):

    def __init__(
        self,
        vocab_size=22,
        embedding_dim=48,
        hidden_dim=64,
        num_classes=3
    ):
        super().__init__()

        self.embedding = nn.Embedding(
            vocab_size,
            embedding_dim,
            padding_idx=0
        )

        self.forward_lstm = nn.LSTM(
            embedding_dim,
            hidden_dim,
            batch_first=True
        )

        self.backward_lstm = nn.LSTM(
            embedding_dim,
            hidden_dim,
            batch_first=True
        )

        self.dropout = nn.Dropout(0.15)

        self.fc = nn.Linear(
            hidden_dim * 2,
            num_classes
        )

    @staticmethod
    def reverse_valid(x, lengths):
        positions = torch.arange(
            x.size(1), device=x.device
        )

        lengths = lengths.to(x.device)

        indices = torch.where(
            positions[None, :] < lengths[:, None],
            lengths[:, None] - 1 - positions[None, :],
            positions[None, :]
        )

        return x.gather(
            1,
            indices.unsqueeze(-1).expand_as(x)
        )

    def forward(self, x, lengths):
        if x.device.type == "cpu" and sys.platform == "darwin":
            with torch.backends.mkldnn.flags(enabled=False):
                return self._forward_impl(x, lengths)

        return self._forward_impl(x, lengths)

    def _forward_impl(self, x, lengths):
        embedded = self.embedding(x)

        forward, _ = self.forward_lstm(embedded)

        reversed_input = self.reverse_valid(
            embedded, lengths
        )

        backward, _ = self.backward_lstm(
            reversed_input
        )

        backward = self.reverse_valid(
            backward, lengths
        )

        combined = torch.cat(
            [forward, backward],
            dim=-1
        )

        return self.fc(self.dropout(combined))
