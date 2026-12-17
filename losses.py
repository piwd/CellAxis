"""Reconstruction, velocity matching and conditional first-moment objectives."""

import torch


def flow_matching_loss(model, batch):
    target, control, labels, noise, time = batch
    weight = time[:, None, None, None]
    state = (1 - weight) * noise + weight * target
    velocity = model(state, time, control, labels)
    return (velocity.float() - (target - noise).float()).square().mean()


def conditional_mean_loss(model, batch, target_means):
    _, control, labels, noise, time = batch
    velocity = model(noise, torch.zeros_like(time), control, labels).float()
    predicted_mean = (noise.float() + velocity).mean(1)
    return (predicted_mean - target_means.detach().float()).square().mean()


def compute_flow_losses(model, batch, target_means, mean_loss_weight=1.0):
    target, control, labels, noise, time = batch
    weight = time[:, None, None, None]
    state = (1 - weight) * noise + weight * target
    if mean_loss_weight:
        velocity = model.forward_pair(state, time, noise, control, labels)
        fm_velocity, mean_velocity = velocity.chunk(2, dim=0)
        predicted_mean = (noise.float() + mean_velocity.float()).mean(1)
        mean_loss = (predicted_mean - target_means.detach().float()).square().mean()
    else:
        fm_velocity = model(state, time, control, labels)
        mean_loss = fm_velocity.new_zeros((), dtype=torch.float32)
    fm_loss = (fm_velocity.float() - (target - noise).float()).square().mean()
    total_loss = fm_loss + mean_loss_weight * mean_loss
    return fm_loss, mean_loss, total_loss


def reconstruction_loss(
    prediction, observed, source_count, weights, response_mask, mix
):
    error = (prediction.float() - observed).square()
    population_error = 0.5 * (
        error[:source_count].mean(0) + error[source_count:].mean(0)
    )
    weighted = population_error * weights
    return (1 - mix) * weighted.mean() + mix * weighted[response_mask].mean()
