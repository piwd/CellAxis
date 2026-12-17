"""Cosine learning-rate decay indexed by completed optimizer updates."""

import math


class UpdateLRScheduler:
    """Use the initial LR on update 1 and 10% on the final planned update.

    Call ``step`` immediately after a successful optimizer update. The horizon
    is the complete training budget, including when a run pauses early.
    """

    def __init__(self, optimizer, total_steps, base_lr):
        if total_steps < 1:
            raise ValueError("total_steps must be positive.")
        self.optimizer = optimizer
        self.total_steps = total_steps
        self.base_lr = base_lr
        self.global_step = 0
        self._apply()

    def _apply(self):
        progress = min(self.global_step / max(1, self.total_steps - 1), 1.0)
        lr = self.base_lr * (0.1 + 0.45 * (1 + math.cos(math.pi * progress)))
        for group in self.optimizer.param_groups:
            group["lr"] = lr

    def step(self):
        self.global_step += 1
        self._apply()

    def state_dict(self):
        return {"total_steps": self.total_steps, "base_lr": self.base_lr,
                "global_step": self.global_step}

    def load_state_dict(self, state):
        if (state["total_steps"], state["base_lr"]) != (self.total_steps, self.base_lr):
            raise ValueError("Resume requires the original update budget and base learning rate.")
        self.global_step = state["global_step"]
        if not 0 <= self.global_step <= self.total_steps:
            raise ValueError("Checkpoint global_step is outside the training budget.")
        self._apply()
