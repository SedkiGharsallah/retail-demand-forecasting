"""PatchTST encoder (Nie et al., ICLR 2023) with the same inputs and negative binomial head as the LSTM.

The input window (context days) is cut into overlapping patches of patch_len days with step
stride. Each patch is flattened and projected to one token of size d_model, a learned position
embedding is added, and a Transformer encoder lets every patch attend to all the others.
The output tokens are flattened and projected to the summary vector read by the LSTM's head.

Differences from the paper: the inputs are all past features (sales, price, calendar, SNAP,
observed flag, static embeddings), not the sales alone; the head is the shared negative binomial
MLP with known future covariates; LayerNorm (pre-norm) instead of BatchNorm; the scaling is the
DeepAR scale of make_batch instead of RevIN.
"""

import torch
from torch import nn

from src.lstm import EMBEDDING_DIMS, LSTMForecaster


def patchify(x: torch.Tensor, patch_len: int, stride: int) -> torch.Tensor:
    """B x L x F -> B x N x (patch_len * F); patch j covers days j * stride .. j * stride + patch_len - 1,
    flattened day by day (all features of its first day, then of the second day, ...)."""
    patches = x.unfold(1, patch_len, stride)
    return patches.transpose(2, 3).flatten(2)


class PatchEncoder(nn.Module):
    """B x context x input_size -> B x output_size."""

    def __init__(
        self,
        input_size: int,
        context: int,
        patch_len: int,
        stride: int,
        d_model: int,
        n_heads: int,
        num_layers: int,
        dropout: float,
        output_size: int,
    ):
        super().__init__()
        if context < patch_len or (context - patch_len) % stride != 0:
            raise ValueError(f"context {context} must be patch_len {patch_len} + a multiple of stride {stride}")
        self.context, self.patch_len, self.stride = context, patch_len, stride
        self.n_patches = (context - patch_len) // stride + 1
        self.projection = nn.Linear(patch_len * input_size, d_model)
        self.position = nn.Parameter(0.02 * torch.randn(1, self.n_patches, d_model))
        layer = nn.TransformerEncoderLayer(
            d_model, n_heads, dim_feedforward=2 * d_model, dropout=dropout,
            batch_first=True, norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            layer, num_layers, norm=nn.LayerNorm(d_model), enable_nested_tensor=False
        )
        self.output = nn.Sequential(
            nn.Flatten(), nn.Dropout(dropout), nn.Linear(self.n_patches * d_model, output_size)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[1] != self.context:
            raise ValueError(f"expected {self.context} days, got {x.shape[1]}")
        tokens = self.projection(patchify(x, self.patch_len, self.stride)) + self.position
        return self.output(self.transformer(tokens))


class PatchTSTForecaster(LSTMForecaster):
    """LSTMForecaster with the LSTM replaced by a PatchEncoder: same inputs, embeddings and head."""

    def __init__(
        self,
        n_past_features: int,
        n_future_features: int,
        cardinalities: list[int],
        context: int = 112,
        patch_len: int = 14,
        stride: int = 7,
        d_model: int = 64,
        n_heads: int = 4,
        num_layers: int = 2,
        dropout: float = 0.1,
        hidden_size: int = 64,
        head_size: int = 64,
        embedding_dims: tuple[int, ...] = EMBEDDING_DIMS,
    ):
        super().__init__(
            n_past_features, n_future_features, cardinalities, hidden_size=hidden_size,
            num_layers=1, dropout=dropout, head_size=head_size, embedding_dims=embedding_dims,
        )
        static_size = sum(embedding_dims) + 1
        self.encoder = PatchEncoder(
            n_past_features + static_size, context, patch_len, stride,
            d_model, n_heads, num_layers, dropout, output_size=hidden_size,
        )

    def encode(self, encoder_input: torch.Tensor) -> torch.Tensor:
        return self.encoder(encoder_input)
