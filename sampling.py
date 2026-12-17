"""Balanced condition schedules and batched cell-set sampling."""

import numpy as np
import torch


def balanced_schedule(keys, rng, repeats=1):
    order = np.tile(np.arange(len(keys)), repeats)
    rng.shuffle(order)
    times = (np.arange(len(order)) + rng.random(len(order))) / len(order)
    rng.shuffle(times)
    return [(keys[index], float(time)) for index, time in zip(order, times)]


def sample_indices(pool, size, rng):
    return rng.choice(pool, size, replace=len(pool) < size)


class FlowBatcher:
    """Prepare several updates while retaining each update's NumPy draw order."""

    def __init__(
        self,
        data,
        latents,
        condition_encoder,
        control_latents,
        config,
        target_means=None,
    ):
        self.data = data
        self.latents = latents
        self.config = config
        self.device = latents.device
        self.key_indices = {key: i for i, key in enumerate(data.keys)}
        self.labels = condition_encoder.raw_conditions(data.keys, self.device).detach()
        self.target_means = target_means
        self.control_offsets, self.control_indices = {}, {}
        offset = 0
        for context, values in control_latents.items():
            self.control_offsets[context] = offset
            self.control_indices[context] = np.arange(len(values))
            offset += len(values)
        self.controls = torch.cat(list(control_latents.values()))

    def batches(self, schedule, rng, batch_size, prefetch_batches=16):
        config = self.config
        condition_ids = torch.tensor(
            [self.key_indices[key] for key, _ in schedule], device=self.device
        )
        times = torch.tensor(
            [t for _, t in schedule], dtype=torch.float32, device=self.device
        )
        chunk_size = batch_size * prefetch_batches
        for chunk_start in range(0, len(schedule), chunk_size):
            chunk_end = min(chunk_start + chunk_size, len(schedule))
            index_blocks, noise_blocks, lengths = [], [], []
            for start in range(chunk_start, chunk_end, batch_size):
                window = schedule[start : min(start + batch_size, chunk_end)]
                rows = []
                for key, _ in window:
                    target_ids = sample_indices(
                        self.data.groups[key], config.set_size, rng
                    )
                    control_ids = sample_indices(
                        self.control_indices[key[0]], config.control_size, rng
                    )
                    rows.append(
                        np.concatenate(
                            (target_ids, control_ids + self.control_offsets[key[0]])
                        )
                    )
                index_blocks.append(np.stack(rows))
                shape = (len(window), config.set_size, *self.latents.shape[1:])
                # Noise follows the target/control draws for this optimizer update.
                noise_blocks.append(rng.standard_normal(shape).astype(np.float32))
                lengths.append(len(window))
            indices = torch.as_tensor(np.concatenate(index_blocks), device=self.device)
            noises = torch.as_tensor(np.concatenate(noise_blocks), device=self.device)
            offset = 0
            for count in lengths:
                local = slice(offset, offset + count)
                global_rows = slice(chunk_start + offset, chunk_start + offset + count)
                ids = indices[local]
                target = self.latents[ids[:, : config.set_size]]
                control = self.controls[ids[:, config.set_size :]]
                condition = condition_ids[global_rows]
                batch = (
                    target,
                    control,
                    self.labels[condition],
                    noises[local],
                    times[global_rows],
                )
                means = (
                    self.target_means[condition]
                    if self.target_means is not None
                    else None
                )
                yield batch, means
                offset += count
