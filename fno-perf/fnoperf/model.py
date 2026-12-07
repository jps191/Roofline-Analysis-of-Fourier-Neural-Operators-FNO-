"""Build the FNO spectral-layer stack from (N, k, C, B, precision, n_layers).

Uses neuraloperator's own FNOBlocks/SpectralConv unmodified. Notation (proposal Sec. 3):
  N  grid size per dim (input N x N)
  k  one-sided retained modes; neuraloperator n_modes = 2k per dim
  M  = 2k(k+1) complex modes kept per channel (stored weight [C, C, 2k, k+1])
  C  channels (in = out), B batch size
Weights are random and inputs synthetic: kernel runtimes depend on shapes and
precision, not values (proposal Sec. 3). Only E0 uses real data.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

import torch

PRECISIONS = ("fp32", "tf32", "mixed")


@dataclass
class LayerConfig:
    N: int = 128
    k: int = 16
    C: int = 64
    B: int = 4
    precision: str = "fp32"          # fp32 | tf32 | mixed
    n_layers: int = 1
    factorization: str | None = None  # None = dense (E1-E4); "cp"/"tucker" only for E0 checks
    rank: float = 1.0
    use_channel_mlp: bool = True      # neuraloperator default (FNO_Medium2d keeps it)
    fno_skip: str = "linear"
    channel_mlp_skip: str = "soft-gating"
    seed: int = 0
    extra: dict = field(default_factory=dict)

    @property
    def n_modes(self) -> tuple[int, int]:
        return (2 * self.k, 2 * self.k)

    @property
    def M(self) -> int:
        return 2 * self.k * (self.k + 1)

    def as_row(self) -> dict:
        d = asdict(self)
        d.pop("extra")
        d.update({"n_modes": f"{2*self.k}x{2*self.k}", "M": self.M})
        return d


def apply_precision_flags(precision: str) -> dict:
    """Set TF32 flags explicitly (both cuBLAS and cuDNN) and return the block precision."""
    if precision not in PRECISIONS:
        raise ValueError(f"precision must be one of {PRECISIONS}, got {precision!r}")
    tf32 = precision == "tf32"
    torch.backends.cuda.matmul.allow_tf32 = tf32
    torch.backends.cudnn.allow_tf32 = tf32
    torch.set_float32_matmul_precision("high" if tf32 else "highest")
    return {"fno_block_precision": "mixed" if precision == "mixed" else "full"}


def build_layer(cfg: LayerConfig, device: str = "cuda"):
    """Return (module, input) for one spectral-layer stack. Flags are set as a side effect."""
    from neuralop.layers.fno_block import FNOBlocks

    p = apply_precision_flags(cfg.precision)
    torch.manual_seed(cfg.seed)
    blocks = FNOBlocks(
        in_channels=cfg.C,
        out_channels=cfg.C,
        n_modes=cfg.n_modes,
        n_layers=cfg.n_layers,
        fno_block_precision=p["fno_block_precision"],
        factorization=cfg.factorization,
        rank=cfg.rank,
        use_channel_mlp=cfg.use_channel_mlp,
        fno_skip=cfg.fno_skip,
        channel_mlp_skip=cfg.channel_mlp_skip,
    ).to(device)
    x = torch.randn(cfg.B, cfg.C, cfg.N, cfg.N, device=device)
    return blocks, x


class LayerStack(torch.nn.Module):
    """Runs all FNOBlocks layers in sequence (FNOBlocks.forward does one index)."""

    def __init__(self, blocks):
        super().__init__()
        self.blocks = blocks

    def forward(self, x):
        for i in range(self.blocks.n_layers):
            x = self.blocks(x, index=i)
        return x
