"""Gradient signal-to-noise ratio, dormant neurons and effective rank."""
from __future__ import annotations

import jax
import jax.numpy as jnp


def flatten_stacked(tree) -> jnp.ndarray:
    """Pytree whose leaves have a leading axis M -> array (M, D)."""
    leaves = jax.tree_util.tree_leaves(tree)
    m = leaves[0].shape[0]
    return jnp.concatenate([x.reshape(m, -1) for x in leaves], axis=1)


def grad_snr(stacked_grads, eps: float = 1e-30):
    """SNR across M minibatch gradients.

    signal = ||mean_m g_m||^2
    noise  = mean_m ||g_m - mean||^2
    snr    = signal / noise

    Returns (snr, signal, noise). ``signal`` and ``noise`` are kept so a
    bias-corrected SNR (signal - noise / (M - 1)) can be computed later.
    """
    g = flatten_stacked(stacked_grads)
    mean = g.mean(axis=0)
    signal = jnp.sum(mean**2)
    noise = jnp.mean(jnp.sum((g - mean) ** 2, axis=1))
    return signal / (noise + eps), signal, noise


def dormant_fraction(h, tau: float = 0.1):
    """Fraction of tau-dormant neurons (Sokar et al., 2023).

    h: (N, W) post-activation features on a fixed batch. Neuron i's score is
    E|h_i| divided by the layer mean of that quantity; dormant if score <= tau.
    """
    s = jnp.mean(jnp.abs(h), axis=0)
    s = s / (jnp.mean(s) + 1e-9)
    return jnp.mean((s <= tau).astype(jnp.float32))


def srank(h, delta: float = 0.01):
    """Effective rank srank_delta (Kumar et al., 2021) of feature matrix (N, W).

    The smallest k such that the top-k singular values hold at least (1 - delta)
    of the sum of all singular values.
    """
    sv = jnp.linalg.svd(h, compute_uv=False)
    c = jnp.cumsum(sv) / (jnp.sum(sv) + 1e-12)
    return jnp.minimum(jnp.sum(c < 1.0 - delta) + 1, sv.shape[0])
