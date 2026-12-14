"""Actor and critic towers with stable, readable parameter names.

Adapted from the ``ActorCritic`` module in PureJaxRL (purejaxrl/ppo.py,
Copyright 2023 Chris Lu, Apache License 2.0). Changes: configurable width,
explicit module names, and the last hidden features are returned for
diagnostics.

Parameter paths (inside ``params``)::

    actor/hidden_0/{kernel,bias}   actor/hidden_1/{kernel,bias}   actor/head/{kernel,bias}
    critic/hidden_0/{kernel,bias}  critic/hidden_1/{kernel,bias}  critic/head/{kernel,bias}
"""
from __future__ import annotations

import flax.linen as nn
import jax.numpy as jnp
import numpy as np
from flax.linen.initializers import constant, orthogonal

N_HIDDEN = 2


def _activation(name: str):
    if name == "relu":
        return nn.relu
    if name == "tanh":
        return nn.tanh
    raise ValueError(f"unknown activation {name!r}")


class Tower(nn.Module):
    """Dense(W) -> act -> Dense(W) -> act -> head."""

    width: int
    out_dim: int
    head_scale: float
    activation: str = "relu"

    @nn.compact
    def __call__(self, x):
        act = _activation(self.activation)
        h = x
        for i in range(N_HIDDEN):
            h = nn.Dense(
                self.width,
                kernel_init=orthogonal(np.sqrt(2)),
                bias_init=constant(0.0),
                name=f"hidden_{i}",
            )(h)
            h = act(h)
        out = nn.Dense(
            self.out_dim,
            kernel_init=orthogonal(self.head_scale),
            bias_init=constant(0.0),
            name="head",
        )(h)
        return out, h


class ActorCritic(nn.Module):
    """Separate actor and critic towers.

    Returns ``(logits, value, (actor_features, critic_features))`` where the
    features are the post-activation outputs of each tower's last hidden layer.
    """

    num_actions: int
    width: int = 256
    activation: str = "relu"

    @nn.compact
    def __call__(self, x):
        logits, actor_h = Tower(
            self.width, self.num_actions, 0.01, self.activation, name="actor"
        )(x)
        value, critic_h = Tower(self.width, 1, 1.0, self.activation, name="critic")(x)
        return logits, jnp.squeeze(value, axis=-1), (actor_h, critic_h)
