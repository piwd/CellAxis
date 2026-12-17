"""Population summaries and joint UMAP inspection of observed/generated cells."""

from pathlib import Path
import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse


def preprocessing_summary(adata):
    populations = (
        adata.obs.groupby(["split", "context", "perturbation"], observed=True)
        .size()
        .rename("cells")
        .reset_index()
    )
    genes = adata.var[["basal", "response"]].sum().rename("genes")
    return populations, genes


def sample_population(adata, size, rng):
    ids = rng.choice(len(adata), min(len(adata), size), replace=False)
    return adata[ids].copy()


def comparison_umap(
    observed,
    generated,
    *,
    context,
    perturbation,
    max_cells=500,
    seed=42,
    n_neighbors=15,
):
    """Fit one PCA/neighbors/UMAP embedding for control, observed and generated cells."""
    import scanpy as sc

    generated = ad.read_h5ad(generated) if isinstance(generated, (str, Path)) else generated
    missing = set(observed.var_names) - set(generated.var_names)
    if missing:
        raise ValueError(f"Generated data is missing {len(missing)} observed genes")
    if max_cells < 2:
        raise ValueError("Set max_cells >= 2")
    same_context = observed.obs["context"].astype(str).eq(str(context))
    control = observed[same_context & observed.obs["perturbation"].astype(str).eq("control")]
    target = observed[
        same_context & observed.obs["perturbation"].astype(str).eq(str(perturbation))
    ]
    same_generated = generated.obs["context"].astype(str).eq(str(context))
    same_generated &= generated.obs["perturbation"].astype(str).eq(str(perturbation))
    predicted = generated[same_generated, observed.var_names]
    populations = {"Control": control, "Observed": target, "Generated": predicted}
    rng = np.random.default_rng(seed)
    parts = {}
    for name, data in populations.items():
        if len(data) < 2:
            raise ValueError(f"{name} population contains {len(data)} cells; provide >= 2")
        sampled = sample_population(data, max_cells, rng)
        parts[name] = ad.AnnData(
            sparse.csr_matrix(sampled.X),
            obs=pd.DataFrame(index=sampled.obs_names),
            var=pd.DataFrame(index=observed.var_names),
        )
    combined = ad.concat(parts, label="population", index_unique="-", join="inner")
    combined.obs_names_make_unique()
    components = min(30, combined.n_obs - 1, combined.n_vars - 1)
    if components < 2:
        raise ValueError("Provide at least three genes for PCA/UMAP")
    sc.pp.pca(combined, n_comps=components, random_state=seed, zero_center=True)
    sc.pp.neighbors(
        combined,
        n_neighbors=min(n_neighbors, combined.n_obs - 1),
        use_rep="X_pca",
        random_state=seed,
    )
    sc.tl.umap(combined, random_state=seed)
    combined.uns["comparison"] = {
        "context": str(context),
        "perturbation": str(perturbation),
        "seed": seed,
        "max_cells": max_cells,
    }
    return combined


def plot_comparison_umap(combined, *, title=None):
    """Plot the shared embedding with consistent colors and axis limits."""
    import matplotlib.pyplot as plt

    palette = {"Control": "#758195", "Observed": "#1A9B8C", "Generated": "#E68145"}
    fig, axes = plt.subplots(1, 4, figsize=(16, 4), sharex=True, sharey=True)
    xy = combined.obsm["X_umap"]
    groups = combined.obs["population"].astype(str).to_numpy()
    for ax, focus in zip(axes, [None, *palette]):
        if focus is not None:
            ax.scatter(xy[:, 0], xy[:, 1], s=8, c="#E6E9ED", alpha=0.5)
        for name, color in palette.items():
            if focus is None or focus == name:
                mask = groups == name
                ax.scatter(xy[mask, 0], xy[mask, 1], s=12, c=color, alpha=0.8, label=name)
        ax.set_title("All populations" if focus is None else focus)
        ax.set_xlabel("UMAP 1")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("UMAP 2")
    axes[0].legend(frameon=False, fontsize=8)
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    return fig
