"""Explicit time, population and condition injection for CAT and gating."""

import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .layers import mlp


class TimeEmbedding(nn.Module):
    def __init__(self, width, output_width=None):
        super().__init__()
        self.register_buffer(
            "frequencies",
            torch.exp(-math.log(10000) * torch.arange(width // 2) / (width // 2)),
        )
        output_width = output_width or width
        self.projection = mlp(width, output_width, output_width)

    def forward(self, time):
        angles = 1000 * time[:, None] * self.frequencies
        return self.projection(torch.cat((angles.sin(), angles.cos()), dim=-1))


class PATCondition(nn.Module):
    """Joint time, perturbation/context labels and control-mean conditioning."""

    def __init__(self, label_size, latent_size, width):
        super().__init__()
        self.time = TimeEmbedding(width)
        self.population = mlp(label_size + latent_size, width, width)

    def forward(self, time, control, labels):
        summary = control.float().mean(1).flatten(1)
        return self.time(time) + self.population(torch.cat((labels, summary), dim=-1))


class CATCondition(nn.Module):
    """Use time/labels for modulation and individual controls as attention memory."""

    def __init__(self, label_size, latent_size, width):
        super().__init__()
        self.time = TimeEmbedding(width)
        self.labels = mlp(label_size, width, width)
        self.memory = nn.Linear(latent_size, width)

    def forward(self, time, control, labels):
        return self.time(time) + self.labels(labels), self.memory(control.flatten(2))


class ProgramGate(nn.Module):
    """Return one mixing coefficient per program: [batch, 1, programs, 1]."""

    def __init__(self, label_size, programs, latent_dim, config):
        super().__init__()
        self.programs = programs
        self.mode = config.gate_mode
        self.register_buffer("fixed_value", torch.tensor(config.initial_gate))
        if self.mode == "fixed":
            return
        width = config.gate_hidden
        self.program = nn.Embedding(programs, width)
        self.labels = nn.Linear(label_size, width)
        self.time = TimeEmbedding(32, width)
        self.statistics = mlp(4 * latent_dim, width, width)
        self.output = nn.Linear(width, 1)
        nn.init.zeros_(self.output.weight)
        nn.init.constant_(
            self.output.bias, math.log(config.initial_gate / (1 - config.initial_gate))
        )

    def forward(self, latent, time, control, labels):
        if self.mode == "fixed":
            return self.fixed_value.expand(len(latent), 1, self.programs, 1)
        statistics = torch.cat(
            (
                latent.mean(1),
                latent.var(1, unbiased=False),
                control.mean(1),
                control.var(1, unbiased=False),
            ),
            dim=-1,
        )
        embedding = (
            self.statistics(statistics)
            + self.program.weight[None]
            + self.labels(labels)[:, None]
            + self.time(time)[:, None]
        )
        return self.output(F.silu(embedding)).sigmoid()[:, None]

    def forward_pair(self, latent, time, control, labels, control_mean):
        if self.mode == "fixed":
            return self.fixed_value.expand(len(latent), 1, self.programs, 1)
        control_variance = control.var(1, unbiased=False)
        statistics = torch.cat(
            (
                latent.mean(1),
                latent.var(1, unbiased=False),
                torch.cat((control_mean, control_mean)),
                torch.cat((control_variance, control_variance)),
            ),
            dim=-1,
        )
        label_embedding = self.labels(labels)
        embedding = (
            self.statistics(statistics)
            + self.program.weight[None]
            + torch.cat((label_embedding, label_embedding))[:, None]
            + self.time(time)[:, None]
        )
        return self.output(F.silu(embedding)).sigmoid()[:, None]


class ConditionEncoder(nn.Module):
    """Map raw perturbation features and context labels to Flow conditions."""

    def __init__(self, conditions, mode="one_hot", embeddings=None, output_dim=64):
        super().__init__()
        self.conditions = conditions
        self.mode = mode
        self.names = []
        self.name_to_index = {}
        self.register_buffer("embedding_table", torch.empty(0, 0), persistent=False)
        if mode == "pretrained":
            if not embeddings:
                raise ValueError(
                    "Provide perturbation_embeddings for pretrained encoding."
                )
            self.input_dim = len(next(iter(embeddings.values())))
            self.embedding_table = torch.empty(0, self.input_dim)
            self.add_embeddings(embeddings)
            self.projection = mlp(self.input_dim, output_dim, output_dim)
            self.output_dim = output_dim + len(conditions.contexts)
        elif mode == "one_hot":
            self.input_dim = len(conditions.perturbations)
            self.output_dim = self.input_dim + len(conditions.contexts)
        else:
            raise ValueError("Condition encoding must be one_hot or pretrained.")

    def add_embeddings(self, embeddings):
        if self.mode != "pretrained":
            raise ValueError(
                "Adding embeddings requires pretrained condition encoding."
            )
        vectors = []
        names = []
        for name, vector in embeddings.items():
            vector = torch.as_tensor(
                vector, dtype=torch.float32, device=self.embedding_table.device
            ).detach()
            if vector.shape != (self.input_dim,) or not torch.isfinite(vector).all():
                raise ValueError(
                    f"Embedding for {name} must be a finite vector of size {self.input_dim}."
                )
            name = str(name)
            if name in self.name_to_index:
                self.embedding_table[self.name_to_index[name]].copy_(vector)
            else:
                self.name_to_index[name] = len(self.names) + len(names)
                names.append(name)
                vectors.append(vector)
        if vectors:
            self.embedding_table = torch.cat(
                (self.embedding_table, torch.stack(vectors))
            )
            self.names.extend(names)

    def raw_conditions(self, keys, device=None):
        device = device or self.embedding_table.device
        if self.mode == "one_hot":
            return torch.as_tensor(
                np.stack([self.conditions.encode(k) for k in keys]), device=device
            )
        indices = []
        contexts = []
        for context, perturbation in keys:
            if perturbation not in self.name_to_index:
                raise ValueError(f"Provide a pretrained embedding for {perturbation}.")
            indices.append(self.name_to_index[perturbation])
            contexts.append(self.conditions.encode_context(context))
        index = torch.tensor(indices, device=self.embedding_table.device)
        vectors = self.embedding_table.index_select(0, index).to(device)
        return torch.cat(
            (vectors, torch.as_tensor(np.stack(contexts), device=device)), dim=-1
        )

    def forward(self, raw):
        if self.mode == "one_hot":
            return raw
        return torch.cat(
            (self.projection(raw[:, : self.input_dim]), raw[:, self.input_dim :]),
            dim=-1,
        )

    def specification(self):
        return {
            "mode": self.mode,
            "input_dim": self.input_dim,
            "output_dim": self.output_dim - len(self.conditions.contexts),
            "embeddings": {
                name: self.embedding_table[i].detach().cpu()
                for i, name in enumerate(self.names)
            },
            "state": {
                key: value.detach().cpu() for key, value in self.state_dict().items()
            },
        }
