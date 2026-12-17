"""Device selection, precision and random initialization."""

from contextlib import nullcontext
import numpy as np
import torch
from .config import RuntimeConfig


def seed_everything(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class DeviceRuntime:
    def __init__(self, config=None, device=None):
        config = config or RuntimeConfig()
        self.config = config
        self.device = torch.device(
            device or config.device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        if self.device.type == "cuda" and self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        if config.precision not in {"fp32", "auto"}:
            raise ValueError("precision must be fp32 or auto.")
        if (
            min(
                config.encode_batch,
                config.ae_validation_cells,
                config.prefetch_batches,
            )
            < 1
        ):
            raise ValueError("Runtime batch sizes must be positive.")
        if not 0 <= config.gpu_memory_fraction <= 1:
            raise ValueError("gpu_memory_fraction must lie in [0, 1].")
        self.bf16 = (
            config.precision == "auto"
            and self.device.type == "cuda"
            and torch.cuda.is_bf16_supported()
        )

    def autocast(self):
        return (
            torch.autocast("cuda", dtype=torch.bfloat16) if self.bf16 else nullcontext()
        )

    def synchronize(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
