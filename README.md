# CellAxis

**Joint Modeling of Perturbation Responses across Latent Programs and Cell Populations**

CellAxis is a conditional flow matching model for predicting single-cell gene expression after a perturbation. Given a population of control cells, a biological context and a perturbation, it generates a population of expression profiles. You can use these profiles to compare changes in mean expression, cell-to-cell variability and cell-state composition.

[Quick start](#quick-start) · [Evaluation](#evaluation) · [Your own data](#using-your-own-data) · [Study datasets](#study-datasets)

## How CellAxis works

1. **Learn gene programs.** An autoencoder compresses each cell into latent program tokens. The encoder and decoder share a soft gene-to-program assignment learned with optimal transport (OT).
2. **Generate a cell population.** A program-axis transformer (PAT) models interactions among programs within each cell. A cell-axis transformer (CAT) models interactions across cells and attends to individual control cells. A learned gate combines their velocity estimates for each program.

During generation, CellAxis integrates the velocity field from Gaussian noise using Heun's method and decodes the resulting cell representations into gene expression. The generated cells are samples from a conditional population, with no one-to-one pairing to input controls.

## Setup

Run the commands from the directory containing the `CellAxis/` package. If your checkout contains `__init__.py` and `models.py` directly, name that directory `CellAxis` and run Python from its parent.

Use a fresh Python 3.11 environment. The Scanpy and AnnData versions below match the study notebooks.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install torch "scanpy==1.11.4" "anndata==0.12.2" "pandas<3" numpy scipy
python -c "import CellAxis; print(CellAxis.__file__)"
```

On Windows PowerShell, activate the environment with `.venv\Scripts\Activate.ps1`. CellAxis selects CUDA when available and otherwise uses the CPU. For larger datasets, allow enough RAM for dense copies of the selected expression matrix.

## Quick start

Run the Python blocks in order in the same session. This small synthetic example checks the workflow without downloading a dataset. Its short training schedule is for testing only.

### 1. Prepare a population

```python
import anndata as ad
import numpy as np
import CellAxis as ca

rng = np.random.default_rng(42)
counts = rng.poisson(2, size=(192, 128)).astype("float32")
counts[96:, :8] += 3

raw = ad.AnnData(X=counts)
raw.obs["context"] = "demo"
raw.obs["perturbation"] = np.repeat(["control", "treatment"], 96)

adata = ca.prepare_data(raw, ca.DataConfig(expression="counts", n_basal=64))
print(adata.obs.groupby(["split", "perturbation"], observed=True).size())
```

### 2. Train the autoencoder and flow

```python
from pathlib import Path

run = Path("runs/demo")
config = ca.ModelConfig()
config.ae.epochs = 2
config.ae.steps = 3
config.ae.warmup_epochs = 1
config.ae.response_mix = 0.0
config.flow.epochs = 2
config.flow.min_epochs = 1
config.flow.generation_every = 1
config.flow.generation_cells = 16
config.flow.generation_steps = 2

model = ca.CellAxisModel(adata, config)
trainer = ca.Trainer(model, output_dir=run)
ae_history = trainer.fit_autoencoder(adata)
flow_history = trainer.fit_flow(adata)
```

### 3. Generate cells from held-out controls

```python
predictor = ca.Predictor.load(run / "flow/checkpoints/best.pt")
predicted = predictor.generate_from_dataset(
    adata, context="demo", perturbation="treatment",
    split="test", cells=32, steps=2, seed=42,
)
assert predicted.shape == (32, adata.n_vars)
ca.save_generated(predicted, run / "predicted.h5ad")
```

The output is an AnnData object with one row per generated cell and one column per selected gene. Expression values are on the model's log1p scale. Only load trusted checkpoints. Keep `flow/autoencoder.pt` alongside the `flow/checkpoints/` directory when moving a trained model.

## Evaluation

Continue in the same session to evaluate all test conditions.

```python
summary = ca.evaluate(
    predictor, adata, output_dir=run / "test", split="test",
    cells=32, steps=2, seeds=(42,), save_predictions=False,
)
print(summary)
```

The evaluator writes `per_draw.csv`, `per_condition.csv` and `summary.csv` to `runs/demo/test/metrics/`. Metrics include mean-expression RMSE, correlation of expression changes, gene-wise variance RMSE, energy distance and sliced Wasserstein distance. By default, flow checkpoint selection uses validation mean-expression RMSE.

## Using your own data

Replace the synthetic input with an AnnData object or an `.h5ad` file. For example, if `X` already contains log1p-transformed expression and vehicle controls are labeled `DMSO`, use the following configuration.

```python
import CellAxis as ca

adata = ca.prepare_data(
    "screen.h5ad",
    ca.DataConfig(
        perturbation_key="drug",
        context_keys=("cell_line",),
        control_values=("DMSO",),
        expression="log1p",
        split_key="split",
    ),
)
```

- **Expression.** Use unique cell and gene identifiers and finite, nonnegative values. Choose `"counts"` for raw counts, `"normalized"` for linear normalized values or `"log1p"` for logged values. Set `layer="counts"` to read counts from that layer.
- **Splits.** The example expects `obs["split"]` to contain `train`, `val` and `test`. Each target population needs at least two cells and two matched controls in the same context and split. Omitting `split_key` splits cells within each population and requires at least six cells per population by default.
- **Generalization.** A cell-level split tests new cells from known conditions. To test unseen context–perturbation pairs, hold out entire pairs. With one-hot encoding, both labels must occur individually in training.
- **Training.** Start with a fresh `ca.ModelConfig()` and a new output directory. Replace the demo labels with values from `adata.obs`. Feature selection and latent standardization use training data only.

### Conditioning on unseen perturbations

For pretrained conditioning, define `embeddings` as a dictionary mapping perturbation labels to equal-length vectors. Include embeddings for validation and test labels as well as training labels. All contexts must be represented in training.

```python
config = ca.ModelConfig()
config.flow.perturbation_encoding = "pretrained"
model = ca.CellAxisModel(adata, config, perturbation_embeddings=embeddings)
```

The genetic perturbation experiments used ESM-2 protein embeddings and summed the two gene vectors for each double perturbation. Install `fair-esm` if you use `CellAxis.embeddings.esm2_embeddings` to extract vectors from protein sequences.

The zebrafish experiments use a custom condition encoder defined in the developmental interpolation notebooks. It combines normalized biological time with Fourier features. Flow time is encoded separately.

## Study datasets

| Task | Data source | Original record |
| --- | --- | --- |
| Drug response across cellular contexts | [sci-Plex3 via pertpy](https://pertpy.scverse.org/) | [GSM4150378](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM4150378) |
| Single- and double-gene perturbations | [PerturBench](https://huggingface.co/datasets/altoslabs/perturbench) | [GSE133344](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE133344) |
| Zebrafish developmental interpolation | [Drop-seq time course](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE106474) | [GSE106587](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE106587) |
| CRISPRi screening and interpretability | [10X010 screen](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM2406681) | [GSE90546](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE90546) |

The study uses dataset-specific gene panels, splits and training settings. The quick start illustrates the Python API and does not reproduce the reported benchmarks.
