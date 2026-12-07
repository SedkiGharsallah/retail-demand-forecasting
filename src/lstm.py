"""LSTM encoder with a negative binomial head, forecasting HORIZON days at once (direct strategy)."""

import torch
from torch import nn
from torch.nn import functional as F

from src.evaluation import HORIZON

EMBEDDING_DIMS = (16, 3, 2, 4, 2)
HORIZON_EMBEDDING_DIM = 8
MIN_DISPERSION = 1e-4


def negative_binomial_nll(
    y: torch.Tensor, mu: torch.Tensor, k: torch.Tensor, mask: torch.Tensor
) -> torch.Tensor:
    """Mean negative log-likelihood of y under NB(mean mu, dispersion k) over the masked cells.

    Variance = mu + mu**2 / k. y must be finite everywhere (masked cells are ignored).
    """
    log_k_mu = torch.log(k + mu)
    log_prob = (
        torch.lgamma(y + k)
        - torch.lgamma(k)
        - torch.lgamma(y + 1)
        + k * (torch.log(k) - log_k_mu)
        + y * (torch.log(mu.clamp_min(1e-8)) - log_k_mu)
    )
    return -(log_prob * mask).sum() / mask.sum().clamp_min(1.0)


class LSTMForecaster(nn.Module):
    """Encode the past with an LSTM, then apply one shared MLP to each of the HORIZON days.

    The MLP sees the encoder summary, the known covariates of the day, static embeddings,
    log(scale) and the day number, and returns the mean mu and the dispersion k.
    """

    def __init__(
        self,
        n_past_features: int,
        n_future_features: int,
        cardinalities: list[int],
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout: float = 0.1,
        head_size: int = 64,
        embedding_dims: tuple[int, ...] = EMBEDDING_DIMS,
    ):
        super().__init__()
        self.embeddings = nn.ModuleList(
            nn.Embedding(n, dim) for n, dim in zip(cardinalities, embedding_dims, strict=True)
        )
        static_size = sum(embedding_dims) + 1
        self.encoder = nn.LSTM(
            n_past_features + static_size,
            hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.horizon_embedding = nn.Embedding(HORIZON, HORIZON_EMBEDDING_DIM)
        self.head = nn.Sequential(
            nn.Linear(hidden_size + n_future_features + static_size + HORIZON_EMBEDDING_DIM, head_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(head_size, 2),
        )

    def forward(
        self, past: torch.Tensor, future: torch.Tensor, static: torch.Tensor, scale: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """past: B x L x P, future: B x H x F, static: B x n_static, scale: B -> (mu, k), each B x H."""
        context = past.shape[1]
        static_vec = torch.cat(
            [emb(static[:, i]) for i, emb in enumerate(self.embeddings)] + [torch.log(scale)[:, None]],
            dim=1,
        )
        encoder_input = torch.cat([past, static_vec[:, None, :].expand(-1, context, -1)], dim=2)
        return self.decode(self.encode(encoder_input), future, static_vec, scale)

    def encode(self, encoder_input: torch.Tensor) -> torch.Tensor:
        """B x L x (P + static) -> B x hidden_size summary of the past (last hidden state)."""
        _, (h_n, _) = self.encoder(encoder_input)
        return h_n[-1]

    def decode(
        self, summary: torch.Tensor, future: torch.Tensor, static_vec: torch.Tensor, scale: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Shared MLP applied to each of the HORIZON days -> (mu, k), each B x H."""
        batch = summary.shape[0]
        steps = self.horizon_embedding(torch.arange(HORIZON, device=summary.device))
        head_input = torch.cat([
            summary[:, None, :].expand(-1, HORIZON, -1),
            future,
            static_vec[:, None, :].expand(-1, HORIZON, -1),
            steps[None, :, :].expand(batch, -1, -1),
        ], dim=2)
        raw = self.head(head_input)
        mu = scale[:, None] * F.softplus(raw[..., 0])
        k = F.softplus(raw[..., 1]) + MIN_DISPERSION
        return mu, k
