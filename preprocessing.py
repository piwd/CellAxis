"""Configurable AnnData preparation; feature fitting only sees training cells."""

from dataclasses import asdict
from .config import DataConfig
from pathlib import Path
import gzip
import json
import shutil
import tempfile

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse


def read_h5ad(path):
    """Read an H5AD or an externally gzip-compressed H5AD."""
    path = Path(path)
    if path.suffix != ".gz":
        return ad.read_h5ad(path)
    with tempfile.TemporaryDirectory() as folder:
        target = Path(folder) / "input.h5ad"
        with gzip.open(path, "rb") as source, target.open("wb") as output:
            shutil.copyfileobj(source, output)
        return ad.read_h5ad(target)


def inspect_data(data):
    a = read_h5ad(data) if isinstance(data, (str, Path)) else data
    columns = {}
    for key in a.obs:
        values = a.obs[key].dropna().astype(str).unique()
        columns[key] = {"n_unique": len(values), "examples": values[:12].tolist()}
    return {
        "shape": list(a.shape),
        "obs": columns,
        "var_columns": a.var.columns.tolist(),
        "layers": list(a.layers),
        "uns_keys": list(a.uns),
    }


def context_labels(obs, keys):
    if not keys:
        return pd.Series("all", index=obs.index)
    if len(keys) == 1:
        return obs[keys[0]].astype(str)
    return (
        obs[list(keys)]
        .astype(str)
        .apply(lambda row: json.dumps(row.tolist(), ensure_ascii=False), axis=1)
    )


def condition_id(context, perturbation):
    """Collision-free identifier used by DataConfig.condition_splits."""
    return json.dumps([str(context), str(perturbation)], ensure_ascii=False)


def split_indices(indices, fractions, rng, minimum):
    indices = rng.permutation(indices)
    if len(indices) < 3 * minimum:
        raise ValueError(
            f"Population of {len(indices)} cells cannot fill three splits "
            f"with >= {minimum} cells each; supply split_key or more cells"
        )
    counts = np.floor(np.array(fractions) * len(indices)).astype(int)
    counts = np.maximum(counts, minimum)
    while counts.sum() > len(indices):
        eligible = np.where(counts > minimum, counts, -1)
        counts[eligible.argmax()] -= 1
    counts[counts.argmax()] += len(indices) - counts.sum()
    return np.split(indices, np.cumsum(counts)[:-1])


def assign_splits(obs, config):
    fractions = np.asarray(config.fractions)
    if len(fractions) != 3 or (fractions <= 0).any() or not np.isclose(fractions.sum(), 1):
        raise ValueError("fractions must contain three positive values summing to 1")
    if config.split_key:
        result = obs[config.split_key].astype(str).map(config.split_map)
        if result.isna().any():
            raise ValueError("split_map does not cover every value in split_key")
        if not set(result) <= {"train", "val", "test"}:
            raise ValueError("split_map values must be train, val or test")
        return result.to_numpy()
    rng = np.random.default_rng(config.seed)
    result = np.full(len(obs), "train", dtype=object)
    names = ("train", "val", "test")
    if config.split_mode == "group":
        if not config.group_key:
            raise ValueError("group split requires group_key, e.g. donor")
        groups = obs[config.group_key].astype(str)
        mapping = dict(config.group_splits)
        if not mapping:
            unique = sorted(groups.unique())
            portions = split_indices(np.arange(len(unique)), fractions, rng, 1)
            mapping = {unique[i]: name for name, part in zip(names, portions) for i in part}
        result = groups.map(mapping).to_numpy()
    elif config.split_mode in {"cell", "condition"}:
        grouped = obs.groupby(["context", "perturbation"], observed=True).indices
        for (context, perturbation), indices in grouped.items():
            if config.split_mode == "condition" and perturbation != "control":
                key = condition_id(context, perturbation)
                result[indices] = config.condition_splits.get(key, "train")
            else:
                for name, part in zip(
                    names, split_indices(indices, fractions, rng, config.min_population)
                ):
                    result[part] = name
        known = {condition_id(c, p) for c, p in grouped if p != "control"}
        if set(config.condition_splits) - known:
            raise ValueError("Unknown condition_splits keys; use condition_id()")
    else:
        raise ValueError("split_mode must be cell, group or condition")
    if not set(result) <= set(names):
        raise ValueError("Every cell/group must map to train, val or test")
    return result


def expression_transform(a, config):
    x = sparse.csr_matrix(a.X, dtype=np.float32)
    if not np.isfinite(x.data).all() or (x.data < 0).any():
        raise ValueError(
            "Expression contains negative or nonfinite values; select a counts or log1p matrix"
        )
    mode = config.expression
    if mode == "auto":
        if "log1p" in a.uns or a.uns.get("expression_scale") == "verified_log1p_input":
            mode = "log1p"
        elif x.nnz and np.allclose(x.data, np.round(x.data), atol=1e-6, rtol=0):
            mode = "counts"
        else:
            raise ValueError(
                "Ambiguous expression scale: set expression='counts', "
                "'normalized' (linear), or 'log1p' explicitly"
            )
    if mode not in {"counts", "normalized", "log1p"}:
        raise ValueError("Unknown expression mode")
    if mode == "counts" and config.normalize_total is not None:
        if config.normalize_total <= 0:
            raise ValueError("normalize_total must be positive or None")
        totals = np.asarray(x.sum(1)).ravel()
        x = sparse.diags(config.normalize_total / np.maximum(totals, 1)) @ x
    if mode != "log1p":
        x.data = np.log1p(x.data)
    # Scanpy can store a non-natural log base; model always uses natural log1p.
    base = a.uns.get("log1p", {}).get("base") if mode == "log1p" else None
    if base is not None:
        x.data *= np.log(float(base))
    a.X = x.tocsr().astype(np.float32)
    a.uns["log1p"] = {"base": None}
    return mode


def top_mask(score, count):
    mask = np.zeros(len(score), dtype=bool)
    if count:
        mask[np.argsort(-np.asarray(score), kind="stable")[:count]] = True
    return mask


def select_hvg_genes(a, config):
    """Select exactly up to n_basal HVGs using training cells only.

    This is the single-gene-set path used when dual_gene_set=False.
    The response mask is set to all-True on the selected HVG panel only as
    a compatibility placeholder for the unchanged AutoEncoder/loss API.
    """
    import scanpy as sc

    train = a.obs["split"].eq("train").to_numpy()
    n_top_genes = min(int(config.n_basal), int(a.n_vars))
    if n_top_genes < 1:
        raise ValueError("n_basal must be positive")

    fit = a[train].copy()
    sc.pp.highly_variable_genes(
        fit,
        flavor="seurat",
        n_top_genes=n_top_genes,
    )
    hvg = fit.var["highly_variable"].to_numpy(dtype=bool)
    n_selected = int(hvg.sum())
    if n_selected == 0:
        raise ValueError("HVG selection returned no genes")

    # Preserve the selector result for auditability, then retain only HVGs.
    a.var["highly_variable"] = hvg
    a = a[:, hvg].copy()

    # The unchanged AutoEncoder requires both masks to be nonempty.
    # In the single-set mode, both masks describe the same selected panel;
    # response-specific weighting therefore reduces to the all-gene loss.
    a.var["basal"] = True
    a.var["response"] = True
    a.uns["hvg_selection"] = {
        "method": "scanpy_seurat",
        "fit_split": "train",
        "requested_n_basal": int(config.n_basal),
        "selected_n_genes": n_selected,
    }
    return a


def select_genes(a, config):
    """Select the basal + perturbation-response union from training cells.

    This function is called only when DataConfig.dual_gene_set is True.
    """
    train = a.obs["split"].eq("train").to_numpy()
    x = a.X[train]
    valid = np.asarray((x > 0).sum(0)).ravel() >= config.min_cells
    if not valid.any():
        raise ValueError("No genes pass training-only min_cells filtering")
    a = a[:, valid].copy()
    x = a.X[train]
    if config.basal_method == "variance":
        if config.variance_population not in {"control", "all"}:
            raise ValueError("variance_population must be control or all")
        pool = (
            x[a.obs.loc[train, "perturbation"].eq("control").to_numpy()]
            if config.variance_population == "control"
            else x
        )
        mean = np.asarray(pool.mean(0)).ravel()
        score = np.maximum(np.asarray(pool.power(2).mean(0)).ravel() - mean**2, 0)
        basal = top_mask(score, config.n_basal)
    elif config.basal_method == "hvg":
        import scanpy as sc

        fit = a[train].copy()
        sc.pp.highly_variable_genes(
            fit, flavor="seurat", n_top_genes=min(config.n_basal, a.n_vars)
        )
        basal = fit.var["highly_variable"].to_numpy()
    else:
        raise ValueError("basal_method must be variance or hvg")
    obs = a.obs.loc[train].reset_index(drop=True)
    groups = obs.groupby(["context", "perturbation"], observed=True).indices
    score = np.zeros(a.n_vars)
    for (context, perturbation), ids in groups.items():
        if perturbation == "control":
            continue
        controls = groups.get((context, "control"))
        if controls is None:
            raise ValueError(f"No training controls for context {context}")
        effect = np.asarray(x[ids].mean(0) - x[controls].mean(0)).ravel()
        score = np.maximum(score, np.abs(effect))
    response = top_mask(score, config.n_response)
    union = basal | response
    a.var["basal"] = basal
    a.var["response"] = response
    a = a[:, union].copy()
    return a


def prepare_data(data, config=None):
    """Prepare data using either an HVG-only or dual basal/response panel.

    dual_gene_set=False selects up to n_basal HVGs from training cells.
    dual_gene_set=True selects the union of the configured basal panel and
    perturbation-responsive genes. All feature selection is train-only.
    """
    config = config or DataConfig()
    a = read_h5ad(data) if isinstance(data, (str, Path)) else data.copy()
    if not isinstance(config.dual_gene_set, bool):
        raise ValueError("dual_gene_set must be a boolean")
    if config.min_population < 1:
        raise ValueError("min_population must be positive")
    if config.n_basal < 1:
        raise ValueError("n_basal must be positive")
    if config.dual_gene_set and min(config.n_response, config.min_cells) < 1:
        raise ValueError("n_response and min_cells must be positive")
    required = [config.perturbation_key, *config.context_keys]
    required += [k for k in (config.split_key, config.group_key) if k]
    for key in required:
        if key not in a.obs or a.obs[key].isna().any():
            raise ValueError(f"Missing key or missing values: obs[{key!r}]")
    if not a.obs_names.is_unique:
        raise ValueError("Cell identifiers must be unique")
    if config.layer:
        a.X = a.layers[config.layer].copy()
        # Reset expression metadata when selecting a linear-expression layer.
        if config.expression != "log1p":
            a.uns.pop("log1p", None)
            a.uns.pop("expression_scale", None)
    if config.gene_key:
        if a.var[config.gene_key].isna().any():
            raise ValueError("gene_key contains missing symbols")
        a.var_names = a.var[config.gene_key].astype(str)
    if not a.var_names.is_unique:
        raise ValueError(
            "Gene identifiers must be unique; aggregate duplicate symbols upstream"
        )
    original_obs = a.obs.copy()
    original = a.obs[config.perturbation_key].astype(str)
    context = context_labels(a.obs, config.context_keys)
    controls = original.isin(config.control_values)
    if not controls.any():
        raise ValueError("No cells match control_values")
    if ((original == "control") & ~controls).any():
        raise ValueError(
            "'control' is reserved; include it in control_values or rename this target"
        )
    if config.perturbations is not None:
        missing = set(config.perturbations) - set(original)
        if missing:
            raise ValueError(f"Unknown requested perturbations: {missing}")
        keep = controls | original.isin(config.perturbations)
        a = a[keep].copy()
        original, context, controls = original[keep], context[keep], controls[keep]
    # Preserve the original metadata before canonicalization.
    a.obs["input_perturbation"] = original.to_numpy()
    a.obs["perturbation"] = np.where(controls, "control", original)
    a.obs["context"] = context.to_numpy()
    split_obs = a.obs.copy()
    for key in (config.split_key, config.group_key):
        if key:
            split_obs[key] = original_obs.loc[a.obs_names, key]
    a.obs["split"] = assign_splits(split_obs, config)
    from .data import PopulationData, Conditions

    # Validate split-local controls and label vocabulary before feature selection.
    available = set(a.obs["split"])
    if not {"train", "val"} <= available:
        raise ValueError("At least train and val splits are required")
    datasets = {s: PopulationData(a, s) for s in sorted(available)}
    vocabulary = Conditions.fit(a.obs)
    for dataset in datasets.values():
        for key in dataset.keys:
            vocabulary.encode_context(key[0])
    n_input_genes = int(a.n_vars)
    mode = expression_transform(a, config)
    if config.dual_gene_set:
        # Select the configured basal panel plus perturbation-responsive genes.
        a = select_genes(a, config)
        feature_fit = "train_only"
        gene_selection = "basal_plus_response"
    else:
        # Single gene-set mode: retain only the top n_basal HVGs.
        a = select_hvg_genes(a, config)
        feature_fit = "train_only"
        gene_selection = "hvg_only"

    a.uns["preprocessing"] = json.dumps(
        {
            "config": asdict(config),
            "input_scale": mode,
            "embedding_initialization": "random",
            "feature_fit": feature_fit,
            "gene_selection": gene_selection,
            "n_input_genes": n_input_genes,
            "n_model_genes": int(a.n_vars),
        },
        ensure_ascii=False,
    )
    a.uns["expression_scale"] = "verified_log1p_input"
    a.uns["gene_selection"] = gene_selection
    return a
