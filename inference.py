"""Generate perturbed cells from a split-local control pool."""

from pathlib import Path
import anndata as ad
import numpy as np
import pandas as pd
import torch
from .config import RuntimeConfig
from .data import dense
from .runtime import DeviceRuntime
from .sampling import sample_indices
from .checkpoints import (
    autoencoder_payload,
    flow_payload,
    read_checkpoint,
    restore_flow,
    save_checkpoint,
)
from .preprocessing import DataConfig, expression_transform


def integrate(model, noise, control, labels, steps):
    """Heun integration; each trajectory uses the same sampled controls."""
    if steps < 1:
        raise ValueError("steps must be positive.")
    state, dt = noise, 1.0 / steps
    for index in range(steps):
        time = state.new_full((len(state),), index * dt)
        first = model(state, time, control, labels).float()
        second = model(state + dt * first, time + dt, control, labels).float()
        state = state + 0.5 * dt * (first + second)
    return state


class Predictor:
    def __init__(self, model, runtime=None, device=None):
        self.runtime = DeviceRuntime(
            runtime or model.config.runtime, device or model.latent_mean.device
        )
        self.model = model.to(self.runtime.device)
        self.autoencoder = model.autoencoder
        self.conditions = model.conditions
        self.mean, self.scale = model.latent_mean, model.latent_scale
        self.set_size, self.control_size = (
            model.config.flow.set_size,
            model.config.flow.control_size,
        )
        self.preprocessing = model.preprocessing
        self.training_objective = {
            "name": "flow_matching_with_conditional_mean",
            "mean_loss_weight": model.config.flow.mean_loss_weight,
        }
        self.metadata = {}

    @classmethod
    def from_model(cls, model, runtime=None):
        return cls(model, runtime=runtime)

    @classmethod
    def load(cls, path, device=None, runtime=None):
        path = Path(path)
        payload = read_checkpoint(path)
        autoencoder = payload.get("autoencoder")
        if autoencoder is None:
            autoencoder = read_checkpoint(path.parent / payload["autoencoder_path"])
        runtime = runtime or RuntimeConfig()
        execution = DeviceRuntime(runtime, device)
        model = restore_flow(payload, execution.device, autoencoder)
        predictor = cls(model, runtime=runtime, device=execution.device)
        predictor.metadata = {
            k: payload[k]
            for k in (
                "epoch",
                "validation_loss",
                "best_metric",
                "best_score",
                "best_value",
            )
            if k in payload
        }
        return predictor

    def save(self, path):
        path = Path(path)
        ae_path = path.with_name(f"{path.stem}.autoencoder.pt")
        save_checkpoint(ae_path, autoencoder_payload(self.autoencoder))
        payload = flow_payload(self.model, ae_path.name)
        payload.update(self.metadata)
        save_checkpoint(path, payload)

    def add_perturbation_embeddings(self, embeddings):
        self.model.add_perturbation_embeddings(embeddings)

    def prepare_controls(self, controls, expression=None):
        """Apply fitted expression settings to a raw control matrix, then align genes."""
        settings = dict(self.preprocessing.get("config", {}))
        if not settings:
            raise ValueError(
                "Provide prepared controls or save fitted preprocessing settings."
            )
        if expression is not None:
            settings["expression"] = expression
        elif settings.get("expression") == "auto":
            settings["expression"] = self.preprocessing["input_scale"]
        config = DataConfig(**settings)
        values = controls.copy()
        if config.layer:
            values.X = values.layers[config.layer].copy()
            if config.expression != "log1p":
                values.uns.pop("log1p", None)
                values.uns.pop("expression_scale", None)
        if config.gene_key:
            values.var_names = values.var[config.gene_key].astype(str)
        expression_transform(values, config)
        return self.align_genes(values)

    def align_genes(self, values):
        if not values.var_names.is_unique:
            raise ValueError("Input gene names must be unique.")
        missing = set(self.autoencoder.genes) - set(values.var_names)
        if missing:
            raise ValueError(f"Input is missing {len(missing)} model genes.")
        return values[:, self.autoencoder.genes].copy()

    def select_controls(self, adata, context, split="test"):
        if not adata.obs_names.is_unique or not adata.var_names.is_unique:
            raise ValueError("Cell IDs and gene names must be unique.")
        mask = (
            adata.obs["split"].astype(str).eq(split)
            & adata.obs["context"].astype(str).eq(str(context))
            & adata.obs["perturbation"].astype(str).eq("control")
        )
        pool = adata[mask, self.autoencoder.genes]
        if pool.n_obs < 2:
            raise ValueError(f"Need >=2 controls in {split}/{context}.")
        return pool[np.argsort(pool.obs_names.astype(str))].copy()

    def generate_from_dataset(
        self, adata, context, perturbation, cells=256, steps=20, seed=42, split="test"
    ):
        controls = self.select_controls(adata, context, split)
        return self.generate(controls, context, perturbation, cells, steps, seed, split)

    @torch.no_grad()
    def encode_controls(self, controls):
        blocks = []
        for start in range(0, controls.n_obs, self.runtime.config.encode_batch):
            values = torch.from_numpy(
                dense(controls.X[start : start + self.runtime.config.encode_batch])
            )
            with self.runtime.autocast():
                blocks.append(
                    self.autoencoder.encode(values.to(self.runtime.device)).float()
                )
        return (torch.cat(blocks) - self.mean) / self.scale

    @torch.no_grad()
    def generate(
        self,
        controls,
        context,
        perturbation,
        cells=256,
        steps=20,
        seed=42,
        split="test",
    ):
        controls = self.select_controls(controls, context, split)
        encoded = self.encode_controls(controls)
        return self.generate_encoded(
            encoded, controls.var, context, perturbation, cells, steps, seed, split
        )

    @torch.no_grad()
    def generate_encoded(
        self,
        encoded,
        genes,
        context,
        perturbation,
        cells=256,
        steps=20,
        seed=42,
        split="test",
    ):
        """Generate several conditions from a previously encoded split-local pool."""
        if cells < 1:
            raise ValueError("cells must be positive.")
        labels = self.model.condition_encoder.raw_conditions(
            [(str(context), str(perturbation))], self.runtime.device
        )
        control_seed, noise_seed = np.random.SeedSequence(seed).spawn(2)
        rng = np.random.default_rng(control_seed)
        noise_rng = np.random.default_rng(noise_seed)
        generated, unique_counts = [], []
        self.model.flow.eval()
        self.model.condition_encoder.eval()
        # Projection is fixed throughout generation of this condition.
        with self.runtime.autocast():
            labels = self.model.condition_encoder(labels)
        for _ in range((cells + self.set_size - 1) // self.set_size):
            ids = sample_indices(np.arange(len(encoded)), self.control_size, rng)
            unique_counts.append(len(np.unique(ids)))
            control = encoded[torch.as_tensor(ids, device=self.runtime.device)][None]
            shape = (1, self.set_size, self.model.programs, self.model.latent_dim)
            noise = torch.as_tensor(
                noise_rng.standard_normal(shape).astype(np.float32),
                device=self.runtime.device,
            )
            with self.runtime.autocast():
                latent = integrate(self.model.flow, noise, control, labels, steps)
                values = self.autoencoder.decode(
                    latent[0] * self.scale + self.mean
                ).float()
            if not torch.isfinite(values).all():
                raise FloatingPointError(
                    "Generated expression contains nonfinite values."
                )
            generated.append(values.cpu().numpy())
        result = ad.AnnData(
            np.concatenate(generated)[:cells],
            var=genes.copy(),
            obs=pd.DataFrame(
                {"context": str(context), "perturbation": str(perturbation)},
                index=[f"generated_{i}" for i in range(cells)],
            ),
        )
        result.uns["generation"] = {
            "seed": seed,
            "steps": steps,
            "solver": "heun",
            "split": split,
            "set_size": self.set_size,
            "control_size": self.control_size,
            "control_pool_size": len(encoded),
            "unique_controls_per_set": unique_counts,
        }
        result.uns["log1p"] = {"base": None}
        return result


def save_generated(adata, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".npz":
        np.savez_compressed(
            path,
            expression=dense(adata.X),
            genes=adata.var_names.to_numpy(dtype=str),
            context=adata.obs["context"].astype(str).to_numpy(dtype=str),
            perturbation=adata.obs["perturbation"].astype(str).to_numpy(dtype=str),
        )
    elif path.suffix == ".h5ad":
        adata.write_h5ad(path)
    else:
        raise ValueError("Use a .npz or .h5ad output path.")
