"""AutoEncoder and program/cell-axis flow models."""

from __future__ import annotations

from dataclasses import asdict

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .config import AutoEncoderConfig
from .layers import (
    CrossAttention,
    FlowBlock,
    SelfAttentionBlock,
    Tokenizer,
    _multihead_attention,
    _scaled_dot_product_attention,
    mlp,
)
from .conditioning import PATCondition, CATCondition, ProgramGate
from .config import FlowMatchingConfig
from .transport import GlobalTransport, initialize_embeddings


class Encoder(nn.Module):
    def __init__(self, config: AutoEncoderConfig) -> None:
        super().__init__()
        self.tokenizer = Tokenizer(config.dim)
        self.attention = CrossAttention(config.dim, config.heads)
        self.output = nn.Linear(config.dim, config.latent_dim)
        self.self_blocks = nn.Sequential(
            *[
                SelfAttentionBlock(config.dim, config.heads)
                for _ in range(config.encoder_layers)
            ]
        )

    def forward(self, values, genes, topics, bias):
        content = self.tokenizer.value(values.unsqueeze(-1))
        hidden = self.attention.static_encoder(topics, genes, content, bias)
        return self.output(self.self_blocks(hidden))


class Decoder(nn.Module):
    def __init__(self, genes: int, config: AutoEncoderConfig) -> None:
        super().__init__()
        self.program = mlp(config.latent_dim, config.dim, config.dim)
        self.attention = CrossAttention(config.dim, config.heads)
        self.output = mlp(config.dim, config.dim, 1)
        self.gene_bias = nn.Parameter(torch.zeros(genes))
        self.self_blocks = nn.Sequential(
            *[
                SelfAttentionBlock(config.dim, config.heads)
                for _ in range(config.decoder_layers)
            ]
        )


class AutoEncoder(nn.Module):
    def __init__(
        self, genes, basal_mask, response_mask, config: AutoEncoderConfig
    ) -> None:
        super().__init__()
        config.validate()
        self.config = config
        self.genes = list(map(str, genes))
        self.gene_embedding = nn.Parameter(torch.zeros(len(genes), config.dim))
        self.register_buffer(
            "basal_mask",
            torch.as_tensor(np.array(basal_mask, copy=True), dtype=torch.bool),
        )
        self.register_buffer(
            "response_mask",
            torch.as_tensor(np.array(response_mask, copy=True), dtype=torch.bool),
        )
        self.register_buffer("gene_mean", torch.zeros(len(genes)))
        self.register_buffer("gene_scale", torch.ones(len(genes)))
        self.register_buffer("effect_scale", torch.tensor(1.0))
        if not self.basal_mask.any() or not self.response_mask.any():
            raise ValueError("Both input masks must be nonempty")
        self.route = GlobalTransport(config)
        self.encoder = Encoder(config)
        self.decoder = Decoder(len(genes), config)
        gene_init, topic_init = initialize_embeddings(len(genes), config)
        with torch.no_grad():
            self.gene_embedding.copy_(gene_init)
            self.route.topics.copy_(topic_init)
        self._plan = None
        self._gene_query = None

    @classmethod
    def from_data(cls, adata, config=None):
        """Build a randomly initialized single-encoder model from prepared genes."""
        config = config or AutoEncoderConfig()
        return cls(
            adata.var_names,
            adata.var["basal"],
            adata.var["response"],
            config,
        )

    def invalidate_cache(self) -> None:
        self._plan = None
        self._gene_query = None

    def train(self, mode: bool = True):
        self.invalidate_cache()
        return super().train(mode)

    def _apply(self, function, recurse=True):
        self.invalidate_cache()
        return super()._apply(function, recurse)

    def load_state_dict(self, state_dict, strict=True, assign=False):
        self.invalidate_cache()
        return super().load_state_dict(state_dict, strict=strict, assign=assign)

    def set_epoch(self, epoch: int) -> None:
        self.invalidate_cache()
        self.route.set_epoch(epoch)

    @torch.no_grad()
    def freeze(self):
        self.eval().requires_grad_(False)
        self._plan = self.routing().detach()
        with torch.autocast(self.gene_embedding.device.type, enabled=False):
            self._gene_query = self.decoder.attention.query(
                self.gene_embedding.float()
            ).detach()
        return self

    def routing(self):
        return self._plan if self._plan is not None else self.route(self.gene_embedding)

    def encode(self, expression, plan=None):
        values = (expression - self.gene_mean) / self.gene_scale
        plan = self.routing() if plan is None else plan
        bias = (
            (plan / plan.sum(0, keepdim=True).clamp_min(1e-12)).T.clamp_min(1e-12).log()
        )
        return self.encoder(values, self.gene_embedding, self.route.topics, bias)

    def decode(self, latent, plan=None):
        plan = self.routing() if plan is None else plan
        topics = self.decoder.self_blocks(
            self.decoder.program(latent) + self.route.topics[None]
        )
        attention = self.decoder.attention
        # Reuse the topic K/V projections across gene chunks.
        key = attention.split_heads(attention.key(topics))
        value = attention.split_heads(attention.value(topics))
        query = (
            self._gene_query
            if self._gene_query is not None
            else attention.query(self.gene_embedding)
        )
        query = query.to(key.dtype)
        bias = (
            (plan / plan.sum(1, keepdim=True).clamp_min(1e-12)).clamp_min(1e-12).log()
        )
        outputs = []
        for start in range(0, len(self.genes), self.config.gene_chunk):
            end = start + self.config.gene_chunk
            hidden = attention.decoder_chunk(
                self.gene_embedding[start:end],
                query[start:end],
                key,
                value,
                bias[start:end],
            )
            logits = (
                self.decoder.output(hidden).squeeze(-1).float()
                + self.decoder.gene_bias[start:end]
            )
            outputs.append(F.softplus(logits))
        return torch.cat(outputs, dim=1)

    def forward(self, expression):
        plan = self.routing()
        return self.decode(self.encode(expression, plan), plan)

    def specification(self) -> dict:
        return {
            "config": asdict(self.config),
            "genes": self.genes,
            "basal_mask": self.basal_mask.cpu(),
            "response_mask": self.response_mask.cpu(),
        }


class PAT(nn.Module):
    """Program-Axis Transformers; each cell attends across its program tokens."""

    def __init__(self, programs, latent_dim, label_size, config):
        super().__init__()
        width = config.pat_width
        self.input = nn.Linear(latent_dim, width)
        self.program_embedding = nn.Parameter(torch.randn(1, programs, width) * 0.02)
        self.condition = PATCondition(label_size, programs * latent_dim, width)
        self.blocks = nn.ModuleList(
            [FlowBlock(width, config.pat_heads) for _ in range(config.pat_depth)]
        )
        self.output = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, latent_dim))
        nn.init.zeros_(self.output[-1].weight)
        nn.init.zeros_(self.output[-1].bias)

    def forward(self, latent, time, control, labels):
        return self.forward_conditioned(latent, self.condition(time, control, labels))

    def forward_conditioned(self, latent, embedding):
        batch, cells, programs, dim = latent.shape
        hidden = self.input(latent.reshape(batch * cells, programs, dim))
        hidden = hidden + self.program_embedding
        for block in self.blocks:
            modulation = block.mod(embedding).repeat_interleave(cells, dim=0)
            hidden = block(hidden, modulation=modulation)
        return self.output(hidden).reshape_as(latent)


class CellAttentionBlock(nn.Module):
    """Cell self-attention followed by control cross-attention and an MLP."""

    def __init__(self, width, heads):
        super().__init__()
        self.norms = nn.ModuleList(
            [nn.LayerNorm(width, elementwise_affine=False) for _ in range(3)]
        )
        self.self_attention = nn.MultiheadAttention(width, heads, batch_first=True)
        self.cross_attention = nn.MultiheadAttention(width, heads, batch_first=True)
        self.memory_norm = nn.LayerNorm(width)
        self.mlp = nn.Sequential(
            nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width)
        )
        self.modulation = nn.Linear(width, 9 * width)
        nn.init.zeros_(self.modulation.weight)
        nn.init.zeros_(self.modulation.bias)

    def modulate(self, hidden, values, index):
        scale, shift = values[3 * index : 3 * index + 2]
        return self.norms[index](hidden) * (1 + scale[:, None]) + shift[:, None]

    def project_memory(self, memory):
        memory = self.memory_norm(memory)
        module = self.cross_attention
        _, key_weight, value_weight = module.in_proj_weight.chunk(3, dim=0)
        _, key_bias, value_bias = module.in_proj_bias.chunk(3, dim=0)
        return F.linear(memory, key_weight, key_bias), F.linear(
            memory, value_weight, value_bias
        )

    def attend_memory(self, query, projected_memory):
        module = self.cross_attention
        width, heads = module.embed_dim, module.num_heads
        query_weight = module.in_proj_weight[:width]
        query_bias = module.in_proj_bias[:width]
        query = F.linear(query, query_weight, query_bias)
        key, value = projected_memory
        batch = query.shape[0]
        query, key, value = [
            x.reshape(batch, x.shape[1], heads, width // heads)
            .transpose(1, 2)
            .contiguous()
            for x in (query, key, value)
        ]
        update = _scaled_dot_product_attention(query, key, value)
        update = update.transpose(1, 2).contiguous().reshape(batch, -1, width)
        return module.out_proj(update)

    def forward(self, hidden, memory, embedding, projected_memory=None):
        values = self.modulation(F.silu(embedding)).chunk(9, dim=-1)
        query = self.modulate(hidden, values, 0)
        hidden = hidden + values[2][:, None] * _multihead_attention(
            self.self_attention, query, query, query
        )
        query = self.modulate(hidden, values, 1)
        if projected_memory is None:
            memory = self.memory_norm(memory)
            update = _multihead_attention(self.cross_attention, query, memory, memory)
        else:
            update = self.attend_memory(query, projected_memory)
        hidden = hidden + values[5][:, None] * update
        return hidden + values[8][:, None] * self.mlp(self.modulate(hidden, values, 2))


class CAT(nn.Module):
    """Cell-Axis Transformers; cells attend to each other and control cells."""

    def __init__(self, programs, latent_dim, label_size, config):
        super().__init__()
        size, width = programs * latent_dim, config.cat_width
        self.input = nn.Linear(size, width)
        self.condition = CATCondition(label_size, size, width)
        self.blocks = nn.ModuleList(
            [
                CellAttentionBlock(width, config.cat_heads)
                for _ in range(config.cat_depth)
            ]
        )
        self.output = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, size))
        nn.init.zeros_(self.output[-1].weight)
        nn.init.zeros_(self.output[-1].bias)

    def forward(self, latent, time, control, labels):
        hidden = self.input(latent.flatten(2))
        embedding, memory = self.condition(time, control, labels)
        for block in self.blocks:
            hidden = block(hidden, memory, embedding)
        return self.output(hidden).reshape_as(latent)


class FlowMatching(nn.Module):
    """Joint PAT/CAT velocity with convex program-wise mixing."""

    def __init__(self, programs, latent_dim, label_size, config=None):
        super().__init__()
        config = config or FlowMatchingConfig()
        config.validate()
        self.config = config
        self.programs, self.latent_dim, self.label_size = (
            programs,
            latent_dim,
            label_size,
        )
        self.pat = PAT(programs, latent_dim, label_size, config)
        self.cat = CAT(programs, latent_dim, label_size, config)
        self.gate = ProgramGate(label_size, programs, latent_dim, config)

    def components(self, latent, time, control, labels):
        pat = self.pat(latent, time, control, labels)
        cat = self.cat(latent, time, control, labels)
        gate = self.gate(latent, time, control, labels)
        return {
            "pat": pat,
            "cat": cat,
            "gate": gate,
            "velocity": (1 - gate) * pat + gate * cat,
        }

    def forward(self, latent, time, control, labels):
        return self.components(latent, time, control, labels)["velocity"]

    def forward_pair(self, state, time, noise, control, labels):
        """Evaluate the sampled path and Gaussian boundary in one batch."""
        latent = torch.cat((state, noise), dim=0)
        times = torch.cat((time, torch.zeros_like(time)), dim=0)
        control_mean = control.float().mean(1)

        population = self.pat.condition.population(
            torch.cat((labels, control_mean.flatten(1)), dim=-1)
        )
        pat_embedding = self.pat.condition.time(times) + torch.cat(
            (population, population)
        )
        pat = self.pat.forward_conditioned(latent, pat_embedding)

        label_embedding = self.cat.condition.labels(labels)
        cat_embedding = self.cat.condition.time(times) + torch.cat(
            (label_embedding, label_embedding)
        )
        memory = self.cat.condition.memory(control.flatten(2))
        hidden = self.cat.input(latent.flatten(2))
        for block in self.cat.blocks:
            key, value = block.project_memory(memory)
            hidden = block(
                hidden,
                None,
                cat_embedding,
                projected_memory=(torch.cat((key, key)), torch.cat((value, value))),
            )
        cat = self.cat.output(hidden).reshape_as(latent)
        gate = self.gate.forward_pair(latent, times, control, labels, control_mean)
        return (1 - gate) * pat + gate * cat


class CellAxisModel(nn.Module):
    """CellAxis autoencoder, condition encoder and Flow model."""

    def __init__(
        self,
        adata=None,
        config=None,
        perturbation_embeddings=None,
        autoencoder=None,
        conditions=None,
    ):
        super().__init__()
        import json
        from dataclasses import fields
        from .config import ModelConfig
        from .conditioning import ConditionEncoder
        from .data import Conditions
        from .runtime import seed_everything

        self.config = config or ModelConfig()
        self.config.validate()
        seed_everything(self.config.seed)
        self.conditions = conditions or Conditions.fit(adata.obs)
        ae_options = {
            f.name: getattr(self.config.ae, f.name) for f in fields(AutoEncoderConfig)
        }
        ae_options["init_seed"] = self.config.seed
        self.autoencoder = autoencoder or AutoEncoder.from_data(
            adata, AutoEncoderConfig(**ae_options)
        )
        self.condition_encoder = ConditionEncoder(
            self.conditions,
            self.config.flow.perturbation_encoding,
            perturbation_embeddings,
            self.config.flow.perturbation_embedding_dim,
        )
        self.flow = self._make_flow()
        shape = (self.programs, self.latent_dim)
        self.register_buffer("latent_mean", torch.zeros(shape))
        self.register_buffer("latent_scale", torch.ones(shape))
        self.preprocessing = (
            json.loads(adata.uns.get("preprocessing", "{}"))
            if adata is not None
            else {}
        )

    @property
    def programs(self):
        return self.autoencoder.config.programs

    @property
    def latent_dim(self):
        return self.autoencoder.config.latent_dim

    def _make_flow(self):
        from dataclasses import fields

        options = {
            f.name: getattr(self.config.flow, f.name)
            for f in fields(FlowMatchingConfig)
        }
        return FlowMatching(
            self.programs,
            self.latent_dim,
            self.condition_encoder.output_dim,
            FlowMatchingConfig(**options),
        )

    def load_autoencoder(self, path):
        from .checkpoints import load_autoencoder

        device = self.latent_mean.device
        self.autoencoder = load_autoencoder(path, device)
        for name, value in asdict(self.autoencoder.config).items():
            setattr(self.config.ae, name, value)
        if (self.flow.programs, self.flow.latent_dim) != (
            self.programs,
            self.latent_dim,
        ):
            self.flow = self._make_flow().to(device)
            self.latent_mean = torch.zeros(
                (self.programs, self.latent_dim), device=device
            )
            self.latent_scale = torch.ones_like(self.latent_mean)
        return self.autoencoder

    def encode(self, values):
        return self.autoencoder.encode(values)

    def decode(self, latent):
        return self.autoencoder.decode(latent)

    def forward(self, latent, time, control, labels):
        return self.flow(latent, time, control, self.condition_encoder(labels))

    def forward_pair(self, state, time, noise, control, labels):
        labels = self.condition_encoder(labels)
        return self.flow.forward_pair(state, time, noise, control, labels)

    def add_perturbation_embeddings(self, embeddings):
        self.condition_encoder.add_embeddings(embeddings)

    def flow_parameters(self):
        from itertools import chain

        return chain(self.flow.parameters(), self.condition_encoder.parameters())
