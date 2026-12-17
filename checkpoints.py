"""Model weights and epoch-boundary training state."""

from dataclasses import asdict, fields
from pathlib import Path
import json
import torch
import numpy as np
from .config import AutoEncoderConfig, ModelConfig
from .models import AutoEncoder, CellAxisModel
from .data import Conditions


def cpu_state(model):
    return {
        name: value.detach().cpu().clone() for name, value in model.state_dict().items()
    }


def save_checkpoint(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def read_checkpoint(path):
    return torch.load(path, map_location="cpu", weights_only=False)


def autoencoder_payload(model):
    return {
        "kind": "autoencoder",
        "specification": model.specification(),
        "model": cpu_state(model),
    }


def restore_autoencoder(payload, device="cpu"):
    spec = payload["specification"]
    with torch.random.fork_rng(devices=[]):
        model = AutoEncoder(
            spec["genes"],
            spec["basal_mask"],
            spec["response_mask"],
            AutoEncoderConfig(**spec["config"]),
        )
    model.load_state_dict(payload["model"])
    return model.to(device).freeze()


def load_autoencoder(path, device="cpu"):
    return restore_autoencoder(read_checkpoint(path), device)


def flow_payload(model, autoencoder_path):
    return {
        "kind": "flow_matching",
        "config": asdict(model.flow.config),
        "experiment_config": asdict(model.config),
        "model": cpu_state(model.flow),
        "condition_encoder": model.condition_encoder.specification(),
        "autoencoder_path": str(autoencoder_path),
        "conditions": asdict(model.conditions),
        "latent_mean": model.latent_mean.detach().cpu(),
        "latent_scale": model.latent_scale.detach().cpu(),
        "set_size": model.config.flow.set_size,
        "control_size": model.config.flow.control_size,
        "preprocessing": model.preprocessing,
        "training_objective": {
            "name": "flow_matching_with_conditional_mean",
            "mean_loss_weight": model.config.flow.mean_loss_weight,
        },
    }


def restore_flow(payload, device="cpu", autoencoder_artifact=None):
    ae_payload = (
        autoencoder_artifact
        if autoencoder_artifact is not None
        else payload["autoencoder"]
    )
    autoencoder = restore_autoencoder(ae_payload, device)
    config = ModelConfig()
    experiment = payload.get("experiment_config", {})
    config.seed = experiment.get("seed", config.seed)
    for group in ("ae", "flow", "runtime"):
        for key, value in experiment.get(group, {}).items():
            setattr(getattr(config, group), key, value)
    for key, value in payload["config"].items():
        setattr(config.flow, key, value)
    for field in fields(AutoEncoderConfig):
        setattr(config.ae, field.name, getattr(autoencoder.config, field.name))
    config.flow.set_size = payload["set_size"]
    config.flow.control_size = payload["control_size"]
    encoder = payload.get("condition_encoder", {"mode": "one_hot", "embeddings": {}})
    config.flow.perturbation_encoding = encoder["mode"]
    if encoder["mode"] == "pretrained":
        config.flow.perturbation_embedding_dim = encoder["output_dim"]
    conditions = Conditions(**payload["conditions"])
    numpy_state = np.random.get_state()
    try:
        with torch.random.fork_rng():
            model = CellAxisModel(
                config=config,
                autoencoder=autoencoder,
                conditions=conditions,
                perturbation_embeddings=encoder["embeddings"],
            )
    finally:
        np.random.set_state(numpy_state)
    model.flow.load_state_dict(payload["model"])
    if "state" in encoder:
        model.condition_encoder.load_state_dict(encoder["state"])
    model.latent_mean = payload["latent_mean"]
    model.latent_scale = payload["latent_scale"]
    model.preprocessing = payload["preprocessing"]
    model = model.to(device).eval()
    model.autoencoder.freeze()
    return model


def write_json(path, values):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(values, indent=2, ensure_ascii=False))
