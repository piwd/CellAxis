"""Split-local populations, train-only statistics and bounded device row caches."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from scipy import sparse

from .runtime import DeviceRuntime


def dense(values) -> np.ndarray:
    return np.asarray(values.toarray() if sparse.issparse(values) else values, dtype=np.float32)


@dataclass
class Conditions:
    perturbations: list[str]
    contexts: list[str]

    @classmethod
    def fit(cls, obs: pd.DataFrame) -> "Conditions":
        train = obs.loc[obs.split.astype(str).eq("train")]
        return cls(
            sorted(set(train.perturbation.astype(str)) - {"control"}),
            sorted(set(train.context.astype(str))),
        )

    def encode(self, key: tuple[str, str]) -> np.ndarray:
        context, perturbation = key
        if context not in self.contexts or perturbation not in self.perturbations:
            raise ValueError(f"Condition {key} is absent from the fitted target vocabulary")
        return np.asarray(
            [perturbation == p for p in self.perturbations]
            + [context == c for c in self.contexts],
            dtype=np.float32,
        )

    def encode_context(self, context):
        if context not in self.contexts:
            raise ValueError(f"Context {context} is absent from the fitted vocabulary.")
        return np.asarray([context == c for c in self.contexts], dtype=np.float32)


class PopulationData:
    def __init__(self, adata, split: str) -> None:
        mask = adata.obs.split.astype(str).eq(split).to_numpy()
        self.x = adata.X[mask].copy()
        self.obs = adata.obs.loc[mask].copy()
        self.genes = list(map(str, adata.var_names))
        self.split = split
        self.controls: dict[str, np.ndarray] = {}
        self.groups: dict[tuple[str, str], np.ndarray] = {}
        grouped = (
            self.obs.reset_index(drop=True)
            .groupby(["context", "perturbation"], observed=True)
            .indices
        )
        for (context, perturbation), indices in grouped.items():
            key = str(context), str(perturbation)
            if perturbation == "control":
                self.controls[str(context)] = np.asarray(indices)
            else:
                self.groups[key] = np.asarray(indices)
        self.keys = sorted(self.groups)
        if not self.keys:
            raise ValueError(f"No target populations in {split}")
        for key, indices in self.groups.items():
            if min(len(indices), len(self.controls.get(key[0], []))) < 2:
                raise ValueError(
                    f"Need at least two targets and matched controls: {split}/{key}"
                )
        self.control_means = {
            c: np.asarray(self.x[idx].mean(0)).ravel().astype(np.float32)
            for c, idx in self.controls.items()
        }
        self.target_means = {
            k: np.asarray(self.x[idx].mean(0)).ravel().astype(np.float32)
            for k, idx in self.groups.items()
        }
        self.effects = {k: self.target_means[k] - self.control_means[k[0]] for k in self.keys}

    def rows(self, indices) -> np.ndarray:
        return dense(self.x[indices])


class TensorRows:
    """Densify once, then index tensors; avoid repeated scipy slicing in training loops."""

    def __init__(self, data: PopulationData, runtime: DeviceRuntime) -> None:
        values = torch.from_numpy(dense(data.x))
        self.device = runtime.device
        capacity = 0
        if self.device.type == "cuda":
            capacity = (
                torch.cuda.mem_get_info(self.device)[0] * runtime.config.gpu_memory_fraction
            )
        if values.numel() * values.element_size() <= capacity:
            self.values = values.to(self.device)
        else:
            self.values = values.pin_memory() if self.device.type == "cuda" else values

    def rows(self, indices) -> torch.Tensor:
        index = torch.as_tensor(indices, device=self.values.device, dtype=torch.long)
        return self.values.index_select(0, index).to(self.device, non_blocking=True)


def training_statistics(
    data: PopulationData, strength: float
) -> tuple[np.ndarray, np.ndarray, dict, float]:
    control = sparse.csr_matrix(data.x[np.concatenate(list(data.controls.values()))])
    mean = np.asarray(control.mean(0)).ravel()
    variance = np.asarray(control.power(2).mean(0)).ravel() - mean**2
    scale = np.sqrt(np.maximum(variance, 0.01))
    effects = np.stack([data.effects[k] for k in data.keys])
    positive = np.abs(effects)[np.abs(effects) > 0]
    quantile = float(np.quantile(positive, 0.95)) if len(positive) else 1.0
    weights = 1 + strength * np.clip(np.abs(effects) / max(quantile, 1e-8), 0, 1)
    effect_scale = max(float(np.sqrt(np.mean(effects**2))), 0.01)
    return (
        mean.astype(np.float32),
        scale.astype(np.float32),
        dict(zip(data.keys, weights.astype(np.float32))),
        effect_scale,
    )
