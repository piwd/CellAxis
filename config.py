"""Configuration for representation learning, flow matching and execution."""

from dataclasses import dataclass, field


@dataclass
class AutoEncoderConfig:
    dim: int = 48
    programs: int = 48
    latent_dim: int = 4
    heads: int = 4
    encoder_layers: int = 4
    decoder_layers: int = 4
    epsilon: float = 0.3
    ot_steps: int = 30
    warmup_epochs: int = 10
    topic_relaxation: float = 1.0
    init_seed: int = 5980
    gene_chunk: int = 1024

    def validate(self):
        if (
            min(
                self.dim,
                self.programs,
                self.latent_dim,
                self.heads,
                self.ot_steps,
                self.gene_chunk,
            )
            < 1
        ):
            raise ValueError(
                "AutoEncoder dimensions and iteration counts must be positive."
            )
        if self.dim % self.heads or self.epsilon <= 0:
            raise ValueError("dim must divide into heads; epsilon must be positive.")
        if not 0 <= self.topic_relaxation <= 1:
            raise ValueError("topic_relaxation must lie in [0, 1].")
        if min(self.encoder_layers, self.decoder_layers, self.warmup_epochs) < 0:
            raise ValueError("Layer counts and warmup_epochs must be nonnegative.")


@dataclass
class FlowMatchingConfig:
    pat_width: int = 128
    pat_depth: int = 4
    pat_heads: int = 4
    cat_width: int = 192
    cat_depth: int = 4
    cat_heads: int = 4
    gate_hidden: int = 64
    gate_mode: str = "learned"
    initial_gate: float = 0.12

    def validate(self):
        for width, heads, depth in [
            (self.pat_width, self.pat_heads, self.pat_depth),
            (self.cat_width, self.cat_heads, self.cat_depth),
        ]:
            if min(width, heads, depth) < 1 or width % heads or width % 2:
                raise ValueError(
                    "Attention widths must be even and divide into positive heads."
                )
        if self.gate_mode not in {"learned", "fixed"}:
            raise ValueError("gate_mode must be learned or fixed.")
        if not 0 <= self.initial_gate <= 1 or self.gate_hidden < 1:
            raise ValueError(
                "initial_gate must lie in [0, 1]; gate_hidden must be positive."
            )


@dataclass
class TrainingConfig:
    epochs: int = 100
    lr: float = 3e-4
    weight_decay: float = 1e-4
    clip: float = 5.0
    patience: int = 20
    min_epochs: int = 20
    min_delta: float = 1e-6
    save_last: bool = True

    def validate(self):
        if min(self.epochs, self.lr, self.clip, self.patience) <= 0:
            raise ValueError(
                "Epochs, learning rate, clipping and patience must be positive."
            )
        if type(self.min_epochs) is not int or self.min_epochs < 0:
            raise ValueError("min_epochs must be a nonnegative integer.")
        if min(self.weight_decay, self.min_epochs, self.min_delta) < 0:
            raise ValueError(
                "Decay, minimum epochs and minimum improvement must be nonnegative."
            )
        if not isinstance(self.save_last, bool):
            raise ValueError("save_last must be a boolean.")


@dataclass
class AutoEncoderTrainingConfig(TrainingConfig):
    steps: int = 120
    batch_size: int = 32
    weight_strength: float = 1.0
    response_mix: float = 0.5

    def validate(self):
        super().validate()
        if min(self.steps, self.batch_size) < 1 or self.weight_strength < 0:
            raise ValueError(
                "Steps and batch_size must be positive; weight_strength nonnegative."
            )
        if not 0 <= self.response_mix <= 1:
            raise ValueError("response_mix must lie in [0, 1].")


@dataclass
class FlowMatchingTrainingConfig(TrainingConfig):
    set_size: int = 32
    control_size: int = 32
    sets_per_batch: int = 1
    condition_repeats: int = 1
    mean_loss_weight: float = 1.0  # Standard conditional first-moment objective.

    def validate(self):
        super().validate()
        import math

        if not math.isfinite(self.mean_loss_weight) or self.mean_loss_weight < 0:
            raise ValueError("mean_loss_weight must be finite and nonnegative.")
        if min(self.set_size, self.control_size) < 2:
            raise ValueError("Cell and control sets must contain at least two cells.")
        if min(self.sets_per_batch, self.condition_repeats) < 1:
            raise ValueError(
                "Batch counts and condition repeats must be positive."
            )


@dataclass
class RuntimeConfig:
    device: str | None = None
    precision: str = "fp32"
    encode_batch: int = 256
    ae_validation_cells: int = 256
    prefetch_batches: int = 16
    gpu_memory_fraction: float = 0.25


@dataclass
class DataConfig:
    perturbation_key: str = "perturbation"
    control_values: tuple[str, ...] = ("control",)
    perturbations: tuple[str, ...] | None = None
    context_keys: tuple[str, ...] = ("context",)
    layer: str | None = None
    gene_key: str | None = None
    split_key: str | None = None
    split_map: dict[str, str] = field(
        default_factory=lambda: {"train": "train", "val": "val", "test": "test"}
    )
    split_mode: str = "cell"  # cell, group, condition; split_key takes precedence
    group_key: str | None = None
    group_splits: dict[str, str] = field(default_factory=dict)
    condition_splits: dict[str, str] = field(default_factory=dict)
    fractions: tuple[float, float, float] = (0.8, 0.1, 0.1)
    seed: int = 5980
    expression: str = "auto"  # auto, counts, log1p, normalized
    normalize_total: float | None = 10000.0
    dual_gene_set: bool = False  # False: HVG-only; True: basal + response union
    basal_method: str = "variance"  # variance or hvg; used only when dual_gene_set=True
    variance_population: str = "control"  # control or all training cells
    n_basal: int = 2000
    n_response: int = 1000
    min_cells: int = 3
    min_population: int = 2


@dataclass
class AEConfig(AutoEncoderConfig, AutoEncoderTrainingConfig):
    """AE architecture and fitting parameters."""

    def validate(self):
        AutoEncoderConfig.validate(self)
        AutoEncoderTrainingConfig.validate(self)


@dataclass
class FlowConfig(FlowMatchingConfig, FlowMatchingTrainingConfig):
    """Flow architecture, objective and generation evaluation."""

    # First evaluation at min_epochs, then every generation_every epochs.
    # min_epochs=0 retains the schedule generation_every, 2*generation_every, ... .
    generation_every: int = 10
    generation_steps: int = 10
    generation_cells: int = 128
    best_metric: str = "mean_rmse"
    perturbation_encoding: str = "one_hot"
    perturbation_embedding_dim: int = 64

    def validate(self):
        FlowMatchingConfig.validate(self)
        FlowMatchingTrainingConfig.validate(self)
        if (
            not all(isinstance(x, int) and not isinstance(x, bool) for x in
                    (self.generation_every, self.generation_steps, self.generation_cells))
            or min(self.generation_every, self.generation_steps) < 1
            or self.generation_cells < 2
        ):
            raise ValueError(
                "Generation interval/steps must be positive; cells must be >=2."
            )
        if self.best_metric not in {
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
        }:
            raise ValueError(f"Unknown best_metric: {self.best_metric}")
        if self.perturbation_encoding not in {"one_hot", "pretrained"}:
            raise ValueError("perturbation_encoding must be one_hot or pretrained.")
        if self.perturbation_embedding_dim < 1:
            raise ValueError("perturbation_embedding_dim must be positive.")


@dataclass
class ModelConfig:
    seed: int = 5980
    ae: AEConfig = field(default_factory=AEConfig)
    flow: FlowConfig = field(default_factory=FlowConfig)
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)

    def validate(self):
        self.ae.validate()
        self.flow.validate()
