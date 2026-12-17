"""Global gene/program transport with random embedding initialization."""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from .config import AutoEncoderConfig


def initialize_embeddings(gene_count: int, config: AutoEncoderConfig):
    """Independent normalized Gaussian gene and program embeddings."""
    generator = torch.Generator().manual_seed(config.init_seed)
    genes = torch.randn(gene_count, config.dim, generator=generator)
    programs = torch.randn(config.programs, config.dim, generator=generator)
    return F.normalize(genes, dim=-1), F.normalize(programs, dim=-1)


class GlobalTransport(nn.Module):
    """Uniform gene mass and balanced or KL-relaxed program mass.

    topic_relaxation=1 is balanced; 0 gives row-only normalization.
    """

    def __init__(self, config: AutoEncoderConfig) -> None:
        super().__init__()
        self.config = config
        self.register_buffer("strength", torch.tensor(0.0 if config.warmup_epochs else 1.0))
        _, programs = initialize_embeddings(0, config)
        self.topics = nn.Parameter(programs)

    def set_epoch(self, epoch: int) -> None:
        warmup = self.config.warmup_epochs
        self.strength.fill_(min(1.0, epoch / warmup) if warmup else 1.0)

    def forward(self, genes: torch.Tensor) -> torch.Tensor:
        with torch.autocast(genes.device.type, enabled=False):
            affinity = (
                F.normalize(genes.float(), dim=-1) @ F.normalize(self.topics.float(), dim=-1).T
            )
            kernel = self.strength * affinity / self.config.epsilon
            gene_count, topic_count = kernel.shape
            row_mass, column_mass = -math.log(gene_count), -math.log(topic_count)
            column_dual = kernel.new_zeros(topic_count)
            for _ in range(self.config.ot_steps):
                row_dual = row_mass - torch.logsumexp(kernel + column_dual[None], dim=1)
                column_dual = self.config.topic_relaxation * (
                    column_mass - torch.logsumexp(kernel + row_dual[:, None], dim=0)
                )
            row_dual = row_mass - torch.logsumexp(kernel + column_dual[None], dim=1)
            return (kernel + row_dual[:, None] + column_dual[None]).exp()

    @torch.no_grad()
    def diagnostics(self, genes: torch.Tensor) -> dict[str, float]:
        plan = self(genes)
        probability = plan / plan.sum(1, keepdim=True)
        mass = plan.sum(0)
        return {
            "row_marginal_max_error": float((plan.sum(1) - 1 / len(plan)).abs().max()),
            "column_uniform_max_error": float((mass - 1 / len(mass)).abs().max()),
            "effective_topics_median": float(
                (-(probability * probability.clamp_min(1e-12).log()).sum(1)).exp().median()
            ),
            "topic_mass_effective_count": float(
                (-(mass * mass.clamp_min(1e-12).log()).sum()).exp()
            ),
        }
