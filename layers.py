"""Attention layers for gene, program and cell tokens."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


def mlp(inputs: int, hidden: int, outputs: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(inputs, hidden), nn.SiLU(), nn.Linear(hidden, outputs))


def _scaled_dot_product_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attn_mask: torch.Tensor | None = None,
    dropout_p: float = 0.0,
) -> torch.Tensor:
    query = query.contiguous()
    key = key.contiguous()
    value = value.contiguous()
    if attn_mask is not None:
        attn_mask = attn_mask.contiguous()
    return F.scaled_dot_product_attention(
        query,
        key,
        value,
        attn_mask=attn_mask,
        dropout_p=dropout_p,
    )


def _multihead_attention(
    module: nn.MultiheadAttention,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
) -> torch.Tensor:
    if (
        not module.batch_first
        or module.kdim != module.embed_dim
        or module.vdim != module.embed_dim
        or module.bias_k is not None
        or module.bias_v is not None
        or module.add_zero_attn
    ):
        return module(query, key, value, need_weights=False)[0]

    width = module.embed_dim
    heads = module.num_heads
    head_dim = width // heads
    batch = query.shape[0]
    query_weight, key_weight, value_weight = module.in_proj_weight.chunk(3, dim=0)
    if module.in_proj_bias is None:
        query_bias = key_bias = value_bias = None
    else:
        query_bias, key_bias, value_bias = module.in_proj_bias.chunk(3, dim=0)

    projected_query = F.linear(query, query_weight, query_bias)
    projected_key = F.linear(key, key_weight, key_bias)
    projected_value = F.linear(value, value_weight, value_bias)

    projected_query = (
        projected_query.reshape(batch, query.shape[1], heads, head_dim)
        .transpose(1, 2)
        .contiguous()
    )
    projected_key = (
        projected_key.reshape(batch, key.shape[1], heads, head_dim).transpose(1, 2).contiguous()
    )
    projected_value = (
        projected_value.reshape(batch, value.shape[1], heads, head_dim)
        .transpose(1, 2)
        .contiguous()
    )

    update = _scaled_dot_product_attention(
        projected_query,
        projected_key,
        projected_value,
        dropout_p=module.dropout if module.training else 0.0,
    )
    update = update.transpose(1, 2).contiguous().reshape(batch, query.shape[1], width)
    return module.out_proj(update)


class Tokenizer(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.value = mlp(1, width, width)


class CrossAttention(nn.Module):
    def __init__(self, width: int, heads: int) -> None:
        super().__init__()
        self.heads = heads
        self.query = nn.Linear(width, width, bias=False)
        self.key = nn.Linear(width, width, bias=False)
        self.value = nn.Linear(width, width, bias=False)
        self.out = nn.Linear(width, width)
        self.norm1 = nn.LayerNorm(width)
        self.norm2 = nn.LayerNorm(width)
        self.ff = mlp(width, 2 * width, width)

    def split_heads(self, value: torch.Tensor) -> torch.Tensor:
        batch, length, width = value.shape
        return value.reshape(batch, length, self.heads, width // self.heads).transpose(1, 2)

    def finish(self, query: torch.Tensor, update: torch.Tensor) -> torch.Tensor:
        update = update.transpose(1, 2).flatten(2)
        hidden = self.norm1(query + self.out(update))
        return self.norm2(hidden + self.ff(hidden))

    def static_encoder(
        self,
        topics: torch.Tensor,
        genes: torch.Tensor,
        values: torch.Tensor,
        bias: torch.Tensor,
    ) -> torch.Tensor:
        """Compute one shared gene/topic attention matrix for the batch.

        Gradients flow through gene/topic embeddings and routing. Softmax uses FP32.
        """
        query = self.split_heads(self.query(topics)[None])
        key = self.split_heads(self.key(genes)[None])
        value = self.split_heads(self.value(values))
        with torch.autocast(values.device.type, enabled=False):
            logits = query.float() @ key.float().transpose(-2, -1) / query.shape[-1] ** 0.5
            probability = (logits + bias[None, None].float()).softmax(-1)
        update = probability.to(value.dtype) @ value
        return self.finish(topics[None].expand(len(values), -1, -1), update)

    def decoder_chunk(
        self,
        gene_queries: torch.Tensor,
        projected_query: torch.Tensor,
        projected_key: torch.Tensor,
        projected_value: torch.Tensor,
        bias: torch.Tensor,
    ) -> torch.Tensor:
        query = self.split_heads(projected_query[None]).expand(len(projected_key), -1, -1, -1)
        update = _scaled_dot_product_attention(
            query,
            projected_key,
            projected_value,
            attn_mask=bias[None, None].to(query.dtype),
            dropout_p=0.0,
        )
        return self.finish(gene_queries[None].expand(len(projected_key), -1, -1), update)


class SelfAttentionBlock(nn.Module):
    """Program self-attention using scaled dot-product attention."""

    def __init__(self, width: int, heads: int) -> None:
        super().__init__()
        self.heads = heads
        self.norm1 = nn.LayerNorm(width)
        self.attention = nn.MultiheadAttention(width, heads, dropout=0.0, batch_first=True)
        self.norm2 = nn.LayerNorm(width)
        self.ff = nn.Sequential(
            nn.Linear(width, 4 * width),
            nn.GELU(),
            nn.Dropout(0.0),
            nn.Linear(4 * width, width),
            nn.Dropout(0.0),
        )

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        hidden = self.norm1(values)
        batch, length, width = hidden.shape
        packed = F.linear(hidden, self.attention.in_proj_weight, self.attention.in_proj_bias)
        packed = packed.reshape(batch, length, 3, self.heads, width // self.heads)
        qkv = packed.permute(2, 0, 3, 1, 4).contiguous()
        query, key, value = qkv.unbind(0)
        update = _scaled_dot_product_attention(query, key, value, dropout_p=0.0)
        update = update.transpose(1, 2).contiguous().reshape(batch, length, width)
        values = values + self.attention.out_proj(update)
        return values + self.ff(self.norm2(values))


class FlowBlock(nn.Module):
    def __init__(self, width: int, heads: int) -> None:
        super().__init__()
        self.heads = heads
        self.norm1 = nn.LayerNorm(width)
        self.norm2 = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.proj = nn.Linear(width, width)
        self.ff = nn.Sequential(
            nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width)
        )
        self.mod = nn.Linear(width, 4 * width)

    def forward(self, values: torch.Tensor, condition=None, modulation=None) -> torch.Tensor:
        if modulation is None:
            modulation = self.mod(condition)
        shift1, scale1, shift2, scale2 = modulation.unsqueeze(1).chunk(4, -1)
        hidden = self.norm1(values) * (1 + scale1) + shift1
        batch, programs, width = hidden.shape
        packed = self.qkv(hidden).reshape(batch, programs, 3, self.heads, width // self.heads)
        qkv = packed.permute(2, 0, 3, 1, 4).contiguous()
        query, key, value = qkv.unbind(0)
        update = _scaled_dot_product_attention(query, key, value, dropout_p=0.0)
        values = values + self.proj(
            update.transpose(1, 2).contiguous().reshape(batch, programs, width)
        )
        return values + self.ff(self.norm2(values) * (1 + scale2) + shift2)
