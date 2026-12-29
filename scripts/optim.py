"""Optimizers: Muon for the weight matrices inside the blocks, Adam for everything else."""

import math

import jax.numpy as jnp

# How much of its running average of the gradient Muon keeps at each step.
MUON_MOMENTUM = 0.95
# Coefficients and number of rounds of the iteration that equalizes singular values (from the Muon write-up).
NEWTON_SCHULZ = (3.4445, -4.7750, 2.0315)
NEWTON_SCHULZ_ROUNDS = 5
# How much Adam keeps of its running averages of the gradient and of the squared gradient.
ADAM_BETAS = (0.8, 0.95)
# Keeps divisions away from zero.
MUON_EPS = 1e-7
ADAM_EPS = 1e-8


def orthogonalize(matrix, dtype):
    """Push every singular value of a matrix toward 1 while keeping its directions."""
    a, b, c = NEWTON_SCHULZ
    # Dividing by the overall size puts every singular value at or below 1, where the iteration works.
    x = (matrix / (jnp.linalg.norm(matrix) + MUON_EPS)).astype(dtype)
    tall = x.shape[0] > x.shape[1]
    if tall:
        x = x.T
    for _ in range(NEWTON_SCHULZ_ROUNDS):
        gram = x @ x.T
        x = a * x + (b * gram + c * gram @ gram) @ x
    return (x.T if tall else x).astype(matrix.dtype)


def muon(param, grad, momentum, lr, weight_decay, dtype):
    """Step a weight matrix of shape (inputs, outputs) so that every direction moves by the same amount."""
    momentum = MUON_MOMENTUM * momentum + (1 - MUON_MOMENTUM) * grad
    # Nesterov momentum: blend the fresh gradient back in to look one step ahead.
    lookahead = (1 - MUON_MOMENTUM) * grad + MUON_MOMENTUM * momentum
    inputs, outputs = param.shape
    # Matrices with more outputs than inputs take a proportionally larger step.
    scale = math.sqrt(max(1, outputs / inputs))
    step = scale * orthogonalize(lookahead, dtype)
    # Cautious weight decay: only shrink weights the step is already pulling toward zero.
    decay = weight_decay * (step * param > 0).astype(param.dtype)
    param = param * (1 - lr * decay) - lr * step
    return param, momentum


def adam(param, grad, mean, variance, step, lr, weight_decay):
    """Step each weight by its average gradient divided by the typical size of its gradient."""
    keep_mean, keep_variance = ADAM_BETAS
    mean = keep_mean * mean + (1 - keep_mean) * grad
    variance = keep_variance * variance + (1 - keep_variance) * grad * grad
    # Both averages start at zero, so early on they are scaled up to compensate.
    mean_now = mean / (1 - keep_mean**step)
    variance_now = variance / (1 - keep_variance**step)
    update = mean_now / (jnp.sqrt(variance_now) + ADAM_EPS)
    # Cautious weight decay: only shrink weights the update is already pulling toward zero.
    decay = weight_decay * (update * param > 0).astype(param.dtype)
    return param * (1 - lr * decay) - lr * update, mean, variance
