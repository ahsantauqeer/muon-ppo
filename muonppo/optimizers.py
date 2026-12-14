"""The five optimizer conditions, the parameter label function, and Muon.

Muon comes from ``optax.contrib.scale_by_muon`` + ``optax.contrib.scale_by_shape``
(Optax 0.2.9). We do *not* use ``optax.contrib.muon`` because it (a) labels every
2D parameter as Muon, which would include the heads, and (b) uses NAdam
(``nesterov=True``) for its Adam branch. Instead we build our own
``optax.partition`` with an explicit label function.

A small pure-JAX reference implementation of the Muon step
(:func:`muon_reference_update`) is kept for testing.
"""
from __future__ import annotations

from typing import Callable

import jax
import jax.numpy as jnp
import optax
from optax.contrib import MuonDimensionNumbers, scale_by_muon

# Not re-exported from optax.contrib in 0.2.9; this is the same function
# optax.contrib.muon chains after scale_by_muon.
from optax.contrib._muon import scale_by_shape

CONDITIONS = ("adam", "adamw", "muon", "muon_critic", "muon_actor")

# Which towers have their hidden matrices trained by Muon.
MUON_TOWERS = {
    "adam": (),
    "adamw": (),
    "muon": ("actor", "critic"),
    "muon_critic": ("critic",),
    "muon_actor": ("actor",),
}

NS_COEFFS = (3.4445, -4.7750, 2.0315)
NS_STEPS = 5
MUON_BETA = 0.95  # Optax default, Nesterov on, never tuned.
ADAM_EPS = 1e-5  # PureJaxRL value.
ADAMW_WEIGHT_DECAY = 1e-4


# --------------------------------------------------------------------------- paths
def path_parts(path) -> tuple[str, ...]:
    out = []
    for k in path:
        for attr in ("key", "name", "idx"):
            if hasattr(k, attr):
                out.append(str(getattr(k, attr)))
                break
        else:
            out.append(str(k))
    return tuple(out)


def path_str(path) -> str:
    return "/".join(path_parts(path))


def _tower(parts) -> str | None:
    for p in parts:
        if p in ("actor", "critic"):
            return p
    return None


def is_hidden_matrix(parts, leaf) -> bool:
    """2D kernel of a hidden Dense layer (input layer included)."""
    return (
        len(parts) >= 2
        and parts[-1] == "kernel"
        and parts[-2].startswith("hidden_")
        and _tower(parts) is not None
        and getattr(leaf, "ndim", 0) == 2
    )


def param_group(parts, leaf) -> str:
    """Logging group: actor_hidden, critic_hidden, heads, hidden_bias."""
    if is_hidden_matrix(parts, leaf):
        return f"{_tower(parts)}_hidden"
    if len(parts) >= 2 and parts[-2] == "head":
        return "heads"
    return "hidden_bias"


GROUPS = ("actor_hidden", "critic_hidden", "heads", "hidden_bias")


def label_params(params, condition: str):
    """Pytree of optimizer labels ('muon', 'adam' or 'adamw') matching params."""
    if condition not in MUON_TOWERS:
        raise ValueError(f"unknown condition {condition!r}")
    towers = MUON_TOWERS[condition]
    base = "adamw" if condition == "adamw" else "adam"

    def f(path, leaf):
        parts = path_parts(path)
        if is_hidden_matrix(parts, leaf) and _tower(parts) in towers:
            return "muon"
        return base

    return jax.tree_util.tree_map_with_path(f, params)


def group_params(params):
    return jax.tree_util.tree_map_with_path(
        lambda p, x: param_group(path_parts(p), x), params
    )


# --------------------------------------------------------------------------- muon
def _muon_dims(updates):
    # Called on the *masked* update tree inside optax.partition: masked leaves are
    # MaskedNode (no array leaves), so tree.map leaves them in place.
    return jax.tree.map(lambda _: MuonDimensionNumbers(reduction_axis=0, output_axis=1), updates)


def muon(learning_rate, beta: float = MUON_BETA) -> optax.GradientTransformation:
    """Momentum (Nesterov) -> Newton-Schulz (5 steps) -> shape scaling -> -lr."""
    return optax.chain(
        scale_by_muon(
            ns_coeffs=NS_COEFFS,
            ns_steps=NS_STEPS,
            beta=beta,
            nesterov=True,
            weight_dimension_numbers=_muon_dims,
        ),
        scale_by_shape(weight_dimension_numbers=_muon_dims),
        optax.scale_by_learning_rate(learning_rate),
    )


def make_optimizer(
    condition: str,
    lr_adam: float | Callable,
    lr_muon: float | Callable,
    max_grad_norm: float,
) -> optax.GradientTransformation:
    """Global-norm clipping, then per-parameter Adam/AdamW/Muon."""
    transforms = {}
    if condition == "adamw":
        transforms["adamw"] = optax.adamw(
            lr_adam, eps=ADAM_EPS, weight_decay=ADAMW_WEIGHT_DECAY
        )
    else:
        transforms["adam"] = optax.adam(lr_adam, eps=ADAM_EPS)
    if MUON_TOWERS[condition]:
        transforms["muon"] = muon(lr_muon)
    return optax.chain(
        optax.clip_by_global_norm(max_grad_norm),
        optax.partition(transforms, lambda p: label_params(p, condition)),
    )


# ------------------------------------------------------------ reference (for tests)
def newton_schulz_reference(g, steps: int = NS_STEPS, coeffs=NS_COEFFS, eps=1e-8):
    """Plain Newton-Schulz orthogonalization (Keller Jordan's formulation)."""
    a, b, c = coeffs
    x = g / (jnp.linalg.norm(g) + eps)
    transposed = x.shape[0] > x.shape[1]
    if transposed:
        x = x.T
    for _ in range(steps):
        A = x @ x.T
        B = b * A + c * A @ A
        x = a * x + B @ x
    return x.T if transposed else x


def muon_reference_update(grads_seq, beta=MUON_BETA):
    """Reference Muon (Nesterov, bias-corrected as in Optax) for a list of 2D grads.

    Returns the final update before shape scaling and learning rate.
    """
    mu = jnp.zeros_like(grads_seq[0])
    out = None
    for t, g in enumerate(grads_seq, start=1):
        mu = beta * mu + (1 - beta) * g
        mu_hat = beta * mu / (1 - beta ** (t + 1)) + (1 - beta) * g / (1 - beta**t)
        out = newton_schulz_reference(mu_hat)
    return out
