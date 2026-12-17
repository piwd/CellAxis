"""Condition-wise expression, effect and distribution evaluation."""

from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from .data import PopulationData, dense
from .inference import save_generated


def correlation(left, right):
    left, right = left - left.mean(), right - right.mean()
    denominator = np.linalg.norm(left) * np.linalg.norm(right)
    return float(left @ right / denominator) if denominator > 1e-15 else np.nan


def distance_sum(left, right, chunk=128):
    total = 0.0
    for start in range(0, len(left), chunk):
        for offset in range(0, len(right), chunk):
            total += cdist(
                left[start : start + chunk], right[offset : offset + chunk]
            ).sum()
    return total


def population_metrics(predicted, observed, control_mean):
    predicted, observed = predicted.astype(np.float64), observed.astype(np.float64)
    predicted_effect = predicted.mean(0) - control_mean
    observed_effect = observed.mean(0) - control_mean
    n, m = len(predicted), len(observed)
    variance = observed.var(0).sum()
    denominator = observed_effect @ observed_effect
    energy = (
        2 * distance_sum(predicted, observed) / (n * m)
        - distance_sum(predicted, predicted) / (n * (n - 1))
        - distance_sum(observed, observed) / (m * (m - 1))
    )
    return {
        "mean_rmse": float(
            np.sqrt(np.square(predicted.mean(0) - observed.mean(0)).mean())
        ),
        "effect_pearson": correlation(predicted_effect, observed_effect),
        "effect_slope": float(predicted_effect @ observed_effect / denominator)
        if denominator > 1e-15
        else np.nan,
        "variance_ratio": float(predicted.var(0).sum() / variance)
        if variance > 1e-15
        else np.nan,
        "energy_u": float(energy / np.sqrt(predicted.shape[1])),
    }


def evaluate(
    predictor,
    adata,
    output_dir,
    split="test",
    cells=256,
    steps=20,
    seeds=(16100,),
    save_predictions=True,
):
    """Generate once per condition/draw; save arrays separately from metric tables."""
    if cells < 2 or not seeds:
        raise ValueError(
            "Evaluation requires at least two generated cells and one seed."
        )
    adata = predictor.align_genes(adata)
    data = PopulationData(adata, split)
    selected = adata[adata.obs["split"].astype(str).eq(split)]
    output = Path(output_dir)
    (output / "metrics").mkdir(parents=True, exist_ok=True)
    masks = {"all": np.ones(adata.n_vars, dtype=bool)}
    for name in ("basal", "response"):
        if name in adata.var and adata.var[name].astype(bool).any():
            masks[name] = adata.var[name].astype(bool).to_numpy()
    rows, files = [], []
    pools = {
        context: predictor.select_controls(adata, context, split)
        for context in data.controls
    }
    encoded = {
        context: predictor.encode_controls(pool) for context, pool in pools.items()
    }
    projection = np.asarray(adata.varm["PCs"]) if "PCs" in adata.varm else None
    for index, key in enumerate(data.keys):
        context, perturbation = key
        controls = pools[context]
        truth = data.rows(data.groups[key])
        reference_mean = data.control_means[context]
        if "control_role" in selected.obs:
            refs = selected[
                (selected.obs["context"].astype(str).eq(context))
                & (selected.obs["perturbation"].astype(str).eq("control"))
                & (selected.obs["control_role"].astype(str).eq("reference"))
            ]
            if refs.n_obs:
                reference_mean = dense(refs.X).mean(0)
        for seed in seeds:
            generated = predictor.generate_encoded(
                encoded[context],
                controls.var,
                context,
                perturbation,
                cells,
                steps,
                seed,
                split,
            )
            filename = f"condition_{index:04d}_seed_{seed}.npz"
            if save_predictions:
                save_generated(generated, output / "generated" / filename)
            files.append(
                {
                    "context": context,
                    "perturbation": perturbation,
                    "seed": seed,
                    "file": filename,
                }
            )
            for name, mask in masks.items():
                values = population_metrics(
                    dense(generated.X)[:, mask],
                    truth[:, mask],
                    reference_mean[mask],
                )
                values.update(
                    generation_metrics(
                        dense(generated.X)[:, mask],
                        truth[:, mask],
                        reference_mean[mask],
                        projection[mask] if projection is not None else None,
                        seed,
                    )
                )
                rows.append(
                    {
                        "context": context,
                        "perturbation": perturbation,
                        "seed": seed,
                        "group": name,
                        **values,
                    }
                )
    draws = pd.DataFrame(rows)
    metrics = [
        "mean_rmse",
        "delta_pearson",
        "mean_pearson",
        "energy",
        "swd",
        "variance_rmse",
        "effect_pearson",
        "effect_slope",
        "variance_ratio",
        "energy_u",
    ]
    conditions = draws.groupby(["context", "perturbation", "group"], as_index=False)[
        metrics
    ].mean()
    summary = conditions.groupby("group", as_index=False)[metrics].mean()
    draws.to_csv(output / "metrics" / "per_draw.csv", index=False)
    conditions.to_csv(output / "metrics" / "per_condition.csv", index=False)
    summary.to_csv(output / "metrics" / "summary.csv", index=False)
    if save_predictions:
        pd.DataFrame(files).to_csv(
            output / "metrics" / "generated_files.csv", index=False
        )
    return summary


def generation_metrics(predicted, observed, control_mean, projection=None, seed=42):
    """The six population metrics used in the experiment notebook."""
    n = min(len(predicted), len(observed))
    ids = np.random.default_rng(seed).choice(len(observed), n, replace=False)
    p = predicted[:n].astype(np.float64)
    y = observed[ids].astype(np.float64)
    zp = p @ projection if projection is not None else p
    zy = y @ projection if projection is not None else y
    directions = np.random.default_rng(seed).normal(size=(zp.shape[1], 64))
    directions /= np.linalg.norm(directions, axis=0)
    energy = (
        2 * distance_sum(zp, zy) - distance_sum(zp, zp) - distance_sum(zy, zy)
    ) / (n * n)
    return {
        "delta_pearson": correlation(
            p.mean(0) - control_mean, y.mean(0) - control_mean
        ),
        "mean_rmse": float(np.sqrt(np.square(p.mean(0) - y.mean(0)).mean())),
        "energy": float(energy),
        "swd": float(
            np.sqrt(
                np.mean(
                    (
                        np.sort(zp @ directions, axis=0)
                        - np.sort(zy @ directions, axis=0)
                    )
                    ** 2
                )
            )
        ),
        "variance_rmse": float(np.sqrt(np.square(p.var(0) - y.var(0)).mean())),
        "mean_pearson": correlation(p.mean(0), y.mean(0)),
    }
