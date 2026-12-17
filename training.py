"""Explicit autoencoder and Flow training loops."""

from dataclasses import asdict
from pathlib import Path
import time
import math
import numpy as np
import pandas as pd
import torch
from .data import Conditions, PopulationData, TensorRows, training_statistics
from .runtime import DeviceRuntime, seed_everything
from .sampling import FlowBatcher, balanced_schedule, sample_indices
from .losses import compute_flow_losses, reconstruction_loss
from .scheduling import UpdateLRScheduler
from .checkpoints import (
    autoencoder_payload,
    flow_payload,
    read_checkpoint,
    restore_autoencoder,
    save_checkpoint,
    write_json,
)


def build_datasets(adata):
    required = {"context", "perturbation", "split"}
    if not required <= set(adata.obs):
        raise ValueError(
            "Prepare context, perturbation and split columns before training."
        )
    available = set(adata.obs["split"].astype(str))
    if not {"train", "val"} <= available or not available <= {"train", "val", "test"}:
        raise ValueError("Provide train and val splits, with an optional test split.")
    return {
        name: PopulationData(adata, name) for name in ("train", "val")
    }, Conditions.fit(adata.obs)


@torch.no_grad()
def encode_populations(model, datasets, runtime):
    model.freeze()
    encoded = {}
    for split in ("train", "val"):
        data = datasets[split]
        blocks = []
        for start in range(0, len(data.obs), runtime.config.encode_batch):
            values = torch.from_numpy(
                data.rows(slice(start, start + runtime.config.encode_batch))
            )
            with runtime.autocast():
                blocks.append(model.encode(values.to(runtime.device)).float().cpu())
        encoded[split] = torch.cat(blocks)
    train = datasets["train"]
    populations = list(train.groups.values()) + list(train.controls.values())
    means = torch.stack([encoded["train"][ids].double().mean(0) for ids in populations])
    seconds = torch.stack(
        [encoded["train"][ids].double().square().mean(0) for ids in populations]
    )
    mean = means.mean(0).float()
    scale = (
        (seconds.mean(0) - means.mean(0).square())
        .clamp_min(0)
        .sqrt()
        .float()
        .clamp_min(0.01)
    )
    latents = {
        split: ((values - mean) / scale).to(runtime.device)
        for split, values in encoded.items()
    }
    return mean.to(runtime.device), scale.to(runtime.device), latents


def train_autoencoder_step(model, values, weights, config, runtime, optimizer):
    optimizer.zero_grad(set_to_none=True)
    with runtime.autocast():
        prediction = model(values)
    loss = reconstruction_loss(
        prediction,
        values,
        config.batch_size,
        weights,
        model.response_mask,
        config.response_mix,
    )
    loss.backward()
    torch.nn.utils.clip_grad_norm_(
        model.parameters(), config.clip, error_if_nonfinite=True
    )
    optimizer.step()
    return loss.detach()


def train_flow_step(model, batch, target_means, config, runtime, optimizer):
    optimizer.zero_grad(set_to_none=True)
    with runtime.autocast():
        fm_loss, mean_loss, loss = compute_flow_losses(
            model, batch, target_means, config.mean_loss_weight
        )
    loss.backward()
    torch.nn.utils.clip_grad_norm_(
        model.flow_parameters(), config.clip, error_if_nonfinite=True
    )
    optimizer.step()
    return torch.stack((loss.detach(), fm_loss.detach(), mean_loss.detach()))


@torch.no_grad()
def validate_autoencoder(model, data, rows, weights, fallback, config, runtime):
    model.freeze()
    keys, device = data.keys, runtime.device
    control_groups = {context: len(keys) + i for i, context in enumerate(data.controls)}
    group_ids = np.empty(len(data.obs), dtype=np.int64)
    for i, key in enumerate(keys):
        group_ids[data.groups[key]] = i
    for context, group in control_groups.items():
        group_ids[data.controls[context]] = group
    group_ids = torch.as_tensor(group_ids, device=device)
    n_groups = len(keys) + len(control_groups)
    counts = torch.bincount(group_ids, minlength=n_groups).float()
    error_sums = torch.zeros((n_groups, len(model.genes)), device=device)
    batch_size = runtime.config.ae_validation_cells
    for start in range(0, len(data.obs), batch_size):
        end = min(start + batch_size, len(data.obs))
        values = rows.rows(np.arange(start, end))
        with runtime.autocast():
            prediction = model(values)
        error_sums.index_add_(
            0, group_ids[start:end], (prediction.float() - values.float()).square()
        )
    group_error = error_sums / counts[:, None]
    matched_controls = torch.tensor(
        [control_groups[key[0]] for key in keys], device=device
    )
    weight_table = torch.stack([weights.get(key, fallback) for key in keys])
    weighted = (
        0.5 * (group_error[: len(keys)] + group_error[matched_controls]) * weight_table
    )
    loss = (1 - config.response_mix) * weighted.mean()
    if config.response_mix:
        loss = loss + config.response_mix * weighted[:, model.response_mask].mean()
    return loss.item()


def training_state(
    optimizer, scheduler, history, best, stale, best_epoch, last_evaluation=0, best_metric=None
):
    return {
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "global_step": scheduler.global_step,
        "history": history,
        "best": best,
        "stale": stale,
        "best_epoch": best_epoch,
        "last_evaluation": last_evaluation,
        "best_metric": best_metric,
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }


def restore_optimizer(optimizer, scheduler, state, device):
    optimizer.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(state["scheduler"])
    torch.set_rng_state(state["torch_rng"])
    if state["cuda_rng"] and device.type == "cuda":
        torch.cuda.set_rng_state_all(state["cuda_rng"])


def metric_score(name, value):
    """Lower score selects better generated populations."""
    if name in {"delta_pearson", "mean_pearson", "effect_pearson"}:
        return -value
    if name in {"effect_slope", "variance_ratio"}:
        return abs(value - 1)
    return value


class Trainer:
    def __init__(self, model, output_dir, device=None):
        self.runtime = DeviceRuntime(model.config.runtime, device)
        self.model = model.to(self.runtime.device)
        self.config = model.config
        self.output_dir = Path(output_dir)
        self.history = []
        self.best_epoch = 0

    def fit_autoencoder(self, adata, resume=False, until_epoch=None):
        config = self.config.ae
        config.validate()
        seed_everything(self.config.seed)
        stage = self.output_dir / "autoencoder"
        checkpoints, metrics = stage / "checkpoints", stage / "metrics"
        checkpoints.mkdir(parents=True, exist_ok=True)
        metrics.mkdir(parents=True, exist_ok=True)
        last = checkpoints / "last.pt"
        end = config.epochs if until_epoch is None else min(config.epochs, until_epoch)
        if end < 1:
            raise ValueError("until_epoch must be positive.")
        if resume and not config.save_last:
            raise ValueError("resume=True requires save_last=True.")
        datasets, _ = build_datasets(adata)
        ae = self.model.autoencoder
        if list(adata.var_names) != ae.genes:
            raise ValueError("Training genes must match AutoEncoder gene order.")
        rows = {split: TensorRows(data, self.runtime) for split, data in datasets.items()}
        mean, scale, weights, effect_scale = training_statistics(
            datasets["train"], config.weight_strength
        )
        weights = {
            key: torch.as_tensor(value, device=self.runtime.device)
            for key, value in weights.items()
        }
        fallback = torch.stack(list(weights.values())).mean(0)
        with torch.no_grad():
            ae.gene_mean.copy_(torch.from_numpy(mean).to(self.runtime.device))
            ae.gene_scale.copy_(torch.from_numpy(scale).to(self.runtime.device))
            ae.effect_scale.fill_(effect_scale)
        ae.requires_grad_(True)
        optimizer = torch.optim.AdamW(
            ae.parameters(), lr=config.lr, weight_decay=config.weight_decay
        )
        scheduler = UpdateLRScheduler(optimizer, config.epochs * config.steps, config.lr)
        start, best, stale, self.best_epoch = 1, float("inf"), 0, 0
        self.history = []
        if resume:
            saved = read_checkpoint(last)
            ae.load_state_dict(saved["model"])
            state = saved["training_state"]
            restore_optimizer(optimizer, scheduler, state, self.runtime.device)
            start, best, stale = saved["epoch"] + 1, state["best"], state["stale"]
            self.history, self.best_epoch = state["history"], state["best_epoch"]
        elif (checkpoints / "best.pt").exists():
            (checkpoints / "best.pt").unlink()
        write_json(stage / "config.json", asdict(self.config))
        keys = datasets["train"].keys
        for epoch in range(start, end + 1):
            if stale >= config.patience and epoch - 1 >= config.min_epochs:
                break
            ae.train().requires_grad_(True)
            ae.set_epoch(epoch - 1)
            rng = np.random.default_rng(self.config.seed + 100000 * epoch)
            total = torch.zeros((), device=self.runtime.device)
            self.runtime.synchronize()
            started = time.perf_counter()
            for _ in range(config.steps):
                key = keys[int(rng.integers(len(keys)))]
                source = sample_indices(
                    datasets["train"].controls[key[0]], config.batch_size, rng
                )
                target = sample_indices(
                    datasets["train"].groups[key], config.batch_size, rng
                )
                values = rows["train"].rows(np.concatenate((source, target)))
                lr = optimizer.param_groups[0]["lr"]
                total += train_autoencoder_step(
                    ae, values, weights[key], config, self.runtime, optimizer
                )
                scheduler.step()
            self.runtime.synchronize()
            train_seconds = time.perf_counter() - started
            train_loss = float(total / config.steps)
            if not np.isfinite(train_loss):
                raise FloatingPointError("Training loss must be finite.")
            validation = validate_autoencoder(
                ae, datasets["val"], rows["val"], weights, fallback, config, self.runtime
            )
            if not np.isfinite(validation):
                raise FloatingPointError("Reconstruction validation loss must be finite.")
            row = {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": validation,
                "learning_rate": lr,
                "optimizer_steps": config.steps,
                "global_step": scheduler.global_step,
                "total_steps": scheduler.total_steps,
                "train_seconds": train_seconds,
            }
            artifact = autoencoder_payload(ae)
            artifact.update(
                epoch=epoch,
                global_step=scheduler.global_step,
                validation_loss=validation,
            )
            if epoch >= min(config.epochs, ae.config.warmup_epochs + 1):
                significant = validation < best - config.min_delta
                if validation < best:
                    best, self.best_epoch = validation, epoch
                    save_checkpoint(checkpoints / "best.pt", artifact)
                stale = 0 if significant or epoch <= config.min_epochs else stale + 1
            self.history.append(row)
            if config.save_last:
                artifact["training_state"] = training_state(
                    optimizer,
                    scheduler,
                    self.history,
                    best,
                    stale,
                    self.best_epoch,
                    epoch,
                )
                save_checkpoint(last, artifact)
            pd.DataFrame(self.history).to_csv(metrics / "history.csv", index=False)
            print(
                f"AE epoch={epoch} train_loss={train_loss:.6f} val_loss={validation:.6f}",
                flush=True,
            )
        if (checkpoints / "best.pt").exists():
            ae.load_state_dict(read_checkpoint(checkpoints / "best.pt")["model"])
        ae.freeze()
        return pd.DataFrame(self.history)

    def fit_flow(self, adata, resume=False, until_epoch=None):
        from .inference import Predictor
        from .evaluation import evaluate

        config = self.config.flow
        config.validate()
        seed_everything(self.config.seed)
        stage = self.output_dir / "flow"
        checkpoints, metrics = stage / "checkpoints", stage / "metrics"
        checkpoints.mkdir(parents=True, exist_ok=True)
        metrics.mkdir(parents=True, exist_ok=True)
        last = checkpoints / "last.pt"
        end = config.epochs if until_epoch is None else min(config.epochs, until_epoch)
        if end < 1:
            raise ValueError("until_epoch must be positive.")
        if resume and not config.save_last:
            raise ValueError("resume=True requires save_last=True.")
        model = self.model
        saved = read_checkpoint(last) if resume else None
        if resume:
            ae_path = checkpoints / saved["autoencoder_path"]
            model.autoencoder = restore_autoencoder(
                read_checkpoint(ae_path), self.runtime.device
            )
            model.flow.load_state_dict(saved["model"])
            encoder = saved.get("condition_encoder", {})
            if encoder.get("mode") == "pretrained":
                model.condition_encoder.add_embeddings(encoder["embeddings"])
            model.condition_encoder.load_state_dict(encoder.get("state", {}))
        else:
            save_checkpoint(
                stage / "autoencoder.pt", autoencoder_payload(model.autoencoder)
            )
            if (checkpoints / "best.pt").exists():
                (checkpoints / "best.pt").unlink()
        if list(adata.var_names) != model.autoencoder.genes:
            raise ValueError("Training genes must match AutoEncoder gene order.")
        self.datasets, conditions = build_datasets(adata)
        if asdict(conditions) != asdict(model.conditions):
            raise ValueError("Model conditions must match the training data.")
        mean, scale, self.latents = encode_populations(
            model.autoencoder, self.datasets, self.runtime
        )
        model.latent_mean, model.latent_scale = mean, scale
        self.control_latents = {}
        for split, data in self.datasets.items():
            self.control_latents[split] = {}
            names = data.obs.index.to_numpy(dtype=str)
            for context, indices in data.controls.items():
                order = np.argsort(names[indices])
                ids = torch.as_tensor(
                    indices[order], device=self.runtime.device, dtype=torch.long
                )
                self.control_latents[split][context] = self.latents[split][ids]
        train = self.datasets["train"]
        self.target_latent_means = torch.stack(
            [
                self.latents["train"][train.groups[key]].float().mean(0)
                for key in train.keys
            ]
        ).detach()
        training_batches = FlowBatcher(
            train,
            self.latents["train"],
            model.condition_encoder,
            self.control_latents["train"],
            config,
            self.target_latent_means,
        )
        model.flow.requires_grad_(True)
        model.condition_encoder.requires_grad_(True)
        optimizer = torch.optim.AdamW(
            model.flow_parameters(), lr=config.lr, weight_decay=config.weight_decay
        )
        updates_per_epoch = math.ceil(
            len(train.keys) * config.condition_repeats / config.sets_per_batch
        )
        scheduler = UpdateLRScheduler(
            optimizer, config.epochs * updates_per_epoch, config.lr
        )
        start, best, stale, self.best_epoch, last_evaluation = 1, float("inf"), 0, 0, 0
        best_value = float("nan")
        self.history = []
        if resume:
            state = saved["training_state"]
            restore_optimizer(optimizer, scheduler, state, self.runtime.device)
            start, best, stale = saved["epoch"] + 1, state["best"], state["stale"]
            self.history, self.best_epoch = state["history"], state["best_epoch"]
            last_evaluation = state.get("last_evaluation", 0)
            best_value = saved.get("best_value", float("nan"))
            if state.get("best_metric") != config.best_metric:
                best, stale, self.best_epoch = float("inf"), 0, 0
                best_value = float("nan")
        write_json(stage / "config.json", asdict(self.config))
        for epoch in range(start, end + 1):
            if stale >= config.patience and epoch - 1 >= config.min_epochs:
                break
            model.flow.train()
            model.condition_encoder.train()
            schedule = balanced_schedule(
                train.keys,
                np.random.default_rng(self.config.seed + 100000 * epoch),
                config.condition_repeats,
            )
            rng = np.random.default_rng(self.config.seed + 100000 * epoch + 50000)
            totals = torch.zeros(3, device=self.runtime.device)
            updates = 0
            self.runtime.synchronize()
            started = time.perf_counter()
            for batch, means in training_batches.batches(
                schedule,
                rng,
                config.sets_per_batch,
                self.runtime.config.prefetch_batches,
            ):
                lr = optimizer.param_groups[0]["lr"]
                totals += train_flow_step(
                    model, batch, means, config, self.runtime, optimizer
                ) * len(batch[0])
                scheduler.step()
                updates += 1
            self.runtime.synchronize()
            train_seconds = time.perf_counter() - started
            train_loss, fm_loss, mean_loss = (totals / len(schedule)).tolist()
            if not np.isfinite([train_loss, fm_loss, mean_loss]).all():
                raise FloatingPointError("Training losses must be finite.")
            row = {
                "epoch": epoch,
                "train_loss": train_loss,
                "train_fm_loss": fm_loss,
                "train_mean_loss": mean_loss,
                "mean_loss_weight": config.mean_loss_weight,
                "learning_rate": lr,
                "optimizer_steps": updates,
                "global_step": scheduler.global_step,
                "total_steps": scheduler.total_steps,
                "train_seconds": train_seconds,
            }
            print(
                f"Flow epoch={epoch} train_loss={train_loss:.6f} lr={lr:.8g}",
                flush=True,
            )
            improved = False
            # Anchor the cadence at min_epochs; do not validate before this point.
            if (
                epoch >= config.min_epochs
                and (epoch - config.min_epochs) % config.generation_every == 0
            ):
                predictor = Predictor.from_model(model, runtime=self.runtime.config)
                summary = evaluate(
                    predictor,
                    adata,
                    metrics / f"epoch_{epoch:04d}",
                    split="val",
                    cells=config.generation_cells,
                    steps=config.generation_steps,
                    seeds=(self.config.seed + 16100,),
                    save_predictions=False,
                )
                values = (
                    summary.loc[summary["group"].eq("all")]
                    .iloc[0]
                    .drop("group")
                    .to_dict()
                )
                row.update(
                    {f"val_{name}": float(value) for name, value in values.items()}
                )
                score = metric_score(config.best_metric, values[config.best_metric])
                significant = np.isfinite(score) and score < best - config.min_delta
                if np.isfinite(score) and score < best:
                    best, self.best_epoch, improved = score, epoch, True
                    best_value = float(values[config.best_metric])
                stale = (
                    0
                    if significant
                    else stale + max(0, epoch - max(last_evaluation, config.min_epochs))
                )
                last_evaluation = epoch
                row["best_epoch"] = self.best_epoch
                row["best_score"] = best
                row["best_value"] = best_value
                print(
                    f"generation epoch={epoch} steps={config.generation_steps} "
                    + " ".join(f"{name}={value:.6f}" for name, value in values.items())
                    + f" best_metric={config.best_metric} best_value={best_value:.6f} best_epoch={self.best_epoch}",
                    flush=True,
                )
            self.history.append(row)
            if config.save_last or improved:
                artifact = flow_payload(model, "../autoencoder.pt")
                artifact.update(
                    epoch=epoch,
                    global_step=scheduler.global_step,
                    best_metric=config.best_metric,
                    best_score=best,
                    best_value=best_value,
                    generation_metrics={
                        k: v for k, v in row.items() if k.startswith("val_")
                    },
                )
                if improved:
                    save_checkpoint(checkpoints / "best.pt", artifact)
                if config.save_last:
                    artifact["training_state"] = training_state(
                        optimizer,
                        scheduler,
                        self.history,
                        best,
                        stale,
                        self.best_epoch,
                        last_evaluation,
                        config.best_metric,
                    )
                    save_checkpoint(last, artifact)
            pd.DataFrame(self.history).to_csv(metrics / "history.csv", index=False)
        if self.best_epoch and (checkpoints / "best.pt").exists():
            best_payload = read_checkpoint(checkpoints / "best.pt")
            model.flow.load_state_dict(best_payload["model"])
            model.condition_encoder.load_state_dict(
                best_payload["condition_encoder"]["state"]
            )
        model.flow.eval()
        model.condition_encoder.eval()
        return pd.DataFrame(self.history)
