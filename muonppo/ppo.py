# Adapted from PureJaxRL, purejaxrl/ppo.py
#   https://github.com/luchris429/purejaxrl (commit 31756b1)
#   Copyright 2023 Chris Lu. Licensed under the Apache License, Version 2.0.
#   See LICENSE-PUREJAXRL in this repository for the full license text.
#
# Changes from the original:
#   * separate actor/critic towers with named parameters (muonppo.networks);
#   * the optimizer is built per condition (muonppo.optimizers) with two
#     learning rates (lr_adam, lr_muon) passed as traced arguments, so seeds and
#     learning rates can be vmapped together in one compiled function;
#   * the per-update metrics are reduced on device (finished-episode returns,
#     losses, KL, clip fractions, update norms, gradient-clip firing);
#   * every DIAG_INTERVAL updates (updates 0, K, 2K, ...) the update also
#     measures gradient SNR across minibatches (at the pre-update parameters)
#     and dormant neurons / srank on a fixed batch of observations.
# The PPO algorithm itself (rollout, GAE, clipped losses, minibatching,
# linear LR annealing) is unchanged.
from __future__ import annotations

import math
from typing import NamedTuple

import distrax
import gymnax
import jax
import jax.numpy as jnp
from flax.training.train_state import TrainState
from gymnax.wrappers.purerl import FlattenObservationWrapper, LogWrapper

from . import diagnostics as D
from .networks import ActorCritic
from .optimizers import GROUPS, group_params, make_optimizer, path_parts


class Transition(NamedTuple):
    done: jnp.ndarray
    action: jnp.ndarray
    value: jnp.ndarray
    reward: jnp.ndarray
    log_prob: jnp.ndarray
    obs: jnp.ndarray
    info: jnp.ndarray


def derived(config) -> dict:
    """Quantities derived from a config (also used by run.py for bookkeeping)."""
    num_updates = int(config["TOTAL_TIMESTEPS"] // config["NUM_STEPS"] // config["NUM_ENVS"])
    k = max(1, num_updates // config.get("NUM_LOG_POINTS", 100))
    return dict(
        NUM_UPDATES=num_updates,
        MINIBATCH_SIZE=config["NUM_ENVS"] * config["NUM_STEPS"] // config["NUM_MINIBATCHES"],
        DIAG_INTERVAL=k,
        NUM_DIAG_POINTS=-(-num_updates // k),
        STEPS_PER_UPDATE=config["NUM_ENVS"] * config["NUM_STEPS"],
        SCORE_UPDATES=max(1, math.ceil(config.get("SCORE_FRACTION", 0.05) * num_updates)),
    )


def make_train(config: dict, condition: str):
    """Returns ``train(rng, lr_adam, lr_muon) -> dict`` (jit/vmap-able)."""
    config = {**config, **derived(config)}
    NU = config["NUM_UPDATES"]
    NM = config["NUM_MINIBATCHES"]
    NE = config["UPDATE_EPOCHS"]
    K = config["DIAG_INTERVAL"]

    env, env_params = gymnax.make(config["ENV_NAME"])
    env = FlattenObservationWrapper(env)
    env = LogWrapper(env)
    num_actions = env.action_space(env_params).n
    network = ActorCritic(num_actions, width=config["WIDTH"], activation=config["ACTIVATION"])

    def schedule(lr):
        if not config["ANNEAL_LR"]:
            return lr

        def f(count):
            frac = 1.0 - (count // (NM * NE)) / NU
            return lr * frac

        return f

    def train(rng, lr_adam, lr_muon):
        # ---------------------------------------------------------- network/opt
        rng, _rng = jax.random.split(rng)
        init_x = jnp.zeros(env.observation_space(env_params).shape)
        params = network.init(_rng, init_x)
        tx = make_optimizer(
            condition, schedule(lr_adam), schedule(lr_muon), config["MAX_GRAD_NORM"]
        )
        train_state = TrainState.create(apply_fn=network.apply, params=params, tx=tx)

        # Static per-leaf info, computed at trace time from the parameter tree.
        flat_with_path = jax.tree_util.tree_flatten_with_path(params)[0]
        leaf_groups = jax.tree_util.tree_leaves(group_params(params))
        leaf_tower_hidden = []
        for path, leaf in flat_with_path:
            parts = path_parts(path)
            g = None
            if leaf.ndim == 2 and parts[-2].startswith("hidden_"):
                g = "actor" if "actor" in parts else "critic"
            leaf_tower_hidden.append(g)

        # ---------------------------------------------------------- env
        rng, _rng = jax.random.split(rng)
        reset_rng = jax.random.split(_rng, config["NUM_ENVS"])
        obsv, env_state = jax.vmap(env.reset, in_axes=(0, None))(reset_rng, env_params)

        # Fixed diagnostic batch: observations from a uniform-random policy.
        rng, _rng = jax.random.split(rng)
        diag_obs = _random_policy_obs(env, env_params, _rng, config)

        # ---------------------------------------------------------- loss
        def loss_fn(params, traj_batch, gae, targets):
            logits, value, _ = network.apply(params, traj_batch.obs)
            pi = distrax.Categorical(logits=logits)
            log_prob = pi.log_prob(traj_batch.action)

            value_pred_clipped = traj_batch.value + (value - traj_batch.value).clip(
                -config["CLIP_EPS"], config["CLIP_EPS"]
            )
            value_losses = jnp.square(value - targets)
            value_losses_clipped = jnp.square(value_pred_clipped - targets)
            value_loss = 0.5 * jnp.maximum(value_losses, value_losses_clipped).mean()

            logratio = log_prob - traj_batch.log_prob
            ratio = jnp.exp(logratio)
            gae = (gae - gae.mean()) / (gae.std() + 1e-8)
            loss_actor1 = ratio * gae
            loss_actor2 = jnp.clip(ratio, 1.0 - config["CLIP_EPS"], 1.0 + config["CLIP_EPS"]) * gae
            loss_actor = -jnp.minimum(loss_actor1, loss_actor2).mean()
            entropy = pi.entropy().mean()

            total_loss = loss_actor + config["VF_COEF"] * value_loss - config["ENT_COEF"] * entropy
            aux = dict(
                value_loss=value_loss,
                actor_loss=loss_actor,
                entropy=entropy,
                approx_kl=((ratio - 1.0) - logratio).mean(),
                clip_frac=(jnp.abs(ratio - 1.0) > config["CLIP_EPS"]).mean(),
            )
            return total_loss, aux

        grad_fn = jax.value_and_grad(loss_fn, has_aux=True)

        def make_minibatches(rng, traj_batch, advantages, targets):
            batch_size = config["MINIBATCH_SIZE"] * NM
            permutation = jax.random.permutation(rng, batch_size)
            batch = (traj_batch, advantages, targets)
            batch = jax.tree.map(lambda x: x.reshape((batch_size,) + x.shape[2:]), batch)
            shuffled = jax.tree.map(lambda x: jnp.take(x, permutation, axis=0), batch)
            return jax.tree.map(lambda x: jnp.reshape(x, [NM, -1] + list(x.shape[1:])), shuffled)

        def group_norms(tree):
            sq = {g: 0.0 for g in GROUPS}
            for g, leaf in zip(leaf_groups, jax.tree_util.tree_leaves(tree)):
                sq[g] = sq[g] + jnp.sum(jnp.square(leaf))
            return {f"upd_norm_{g}": jnp.sqrt(v) for g, v in sq.items()}

        # ---------------------------------------------------------- one update
        def compute_diag(operand):
            params, rng, traj_batch, advantages, targets = operand
            mbs = make_minibatches(rng, traj_batch, advantages, targets)

            def mb_grad(mb):
                return grad_fn(params, *mb)[1]

            grads = jax.vmap(mb_grad)(mbs)  # leaves (NM, ...)
            gleaves = jax.tree_util.tree_leaves(grads)
            out = {}
            for tower in ("actor", "critic"):
                sel = [g for g, t in zip(gleaves, leaf_tower_hidden) if t == tower]
                snr, sig, noise = D.grad_snr(sel)
                out[f"snr_{tower}"] = snr
                out[f"snr_signal_{tower}"] = sig
                out[f"snr_noise_{tower}"] = noise
            _, _, (h_a, h_c) = network.apply(params, diag_obs)
            out["dormant_actor"] = D.dormant_fraction(h_a, 0.1)
            out["dormant_critic"] = D.dormant_fraction(h_c, 0.1)
            out["srank_actor"] = D.srank(h_a, 0.01)
            out["srank_critic"] = D.srank(h_c, 0.01)
            return {k: v.astype(jnp.float32) for k, v in out.items()}

        diag_keys = [
            f"snr{x}_{t}" for t in ("actor", "critic") for x in ("", "_signal", "_noise")
        ] + [f"{x}_{t}" for x in ("dormant", "srank") for t in ("actor", "critic")]

        def no_diag(operand):
            return {k: jnp.zeros((), jnp.float32) for k in diag_keys}

        def update_step(runner_state, update_idx):
            train_state, env_state, last_obs, rng = runner_state

            def _env_step(carry, _):
                train_state, env_state, last_obs, rng = carry
                rng, _rng = jax.random.split(rng)
                logits, value, _ = network.apply(train_state.params, last_obs)
                pi = distrax.Categorical(logits=logits)
                action = pi.sample(seed=_rng)
                log_prob = pi.log_prob(action)
                rng, _rng = jax.random.split(rng)
                rng_step = jax.random.split(_rng, config["NUM_ENVS"])
                obsv, env_state, reward, terminated, truncated, info = jax.vmap(
                    env.step, in_axes=(0, 0, 0, None)
                )(rng_step, env_state, action, env_params)
                # gymnax >= 1.0 splits done into terminated/truncated. PureJaxRL was
                # written for the old combined flag, so we recombine it: truncation
                # is treated as termination (no bootstrapping), as in the original.
                done = jnp.logical_or(terminated, truncated)
                info = {
                    "returned_episode": info["returned_episode"],
                    "returned_episode_returns": info["returned_episode_returns"],
                }
                t = Transition(done, action, value, reward, log_prob, last_obs, info)
                return (train_state, env_state, obsv, rng), t

            (train_state, env_state, last_obs, rng), traj_batch = jax.lax.scan(
                _env_step, (train_state, env_state, last_obs, rng), None, config["NUM_STEPS"]
            )

            _, last_val, _ = network.apply(train_state.params, last_obs)

            def _get_advantages(gae_and_next_value, transition):
                gae, next_value = gae_and_next_value
                done, value, reward = transition.done, transition.value, transition.reward
                delta = reward + config["GAMMA"] * next_value * (1 - done) - value
                gae = delta + config["GAMMA"] * config["GAE_LAMBDA"] * (1 - done) * gae
                return (gae, value), gae

            _, advantages = jax.lax.scan(
                _get_advantages,
                (jnp.zeros_like(last_val), last_val),
                traj_batch,
                reverse=True,
                unroll=16,
            )
            targets = advantages + traj_batch.value

            # ---- diagnostics every DIAG_INTERVAL updates, at fixed params (before
            # this update's SGD steps). update_idx is not batched under vmap, so
            # this stays a real branch and costs nothing on other updates.
            rng, _rng = jax.random.split(rng)
            diag_out = jax.lax.cond(
                update_idx % K == 0,
                compute_diag,
                no_diag,
                (train_state.params, _rng, traj_batch, advantages, targets),
            )

            # ---- PPO epochs
            def _update_minibatch(train_state, mb):
                (_, aux), grads = grad_fn(train_state.params, *mb)
                gnorm = _global_norm(grads)
                new_state = train_state.apply_gradients(grads=grads)
                delta = jax.tree.map(lambda a, b: a - b, new_state.params, train_state.params)
                m = dict(aux)
                m["grad_norm"] = gnorm
                m["clip_fired"] = (gnorm > config["MAX_GRAD_NORM"]).astype(jnp.float32)
                m.update(group_norms(delta))
                return new_state, m

            def _update_epoch(carry, _):
                train_state, rng = carry
                rng, _rng = jax.random.split(rng)
                mbs = make_minibatches(_rng, traj_batch, advantages, targets)
                train_state, m = jax.lax.scan(_update_minibatch, train_state, mbs)
                return (train_state, rng), m

            (train_state, rng), m = jax.lax.scan(_update_epoch, (train_state, rng), None, NE)
            metrics = jax.tree.map(jnp.mean, m)
            done_mask = traj_batch.info["returned_episode"]
            metrics["ep_return_sum"] = jnp.sum(
                traj_batch.info["returned_episode_returns"] * done_mask
            )
            metrics["ep_count"] = jnp.sum(done_mask).astype(jnp.float32)

            runner_state = (train_state, env_state, last_obs, rng)
            return runner_state, metrics, diag_out

        rng, _rng = jax.random.split(rng)
        runner_state = (train_state, env_state, obsv, _rng)

        def step(rs, i):
            rs, m, d = update_step(rs, i)
            return rs, (m, d)

        runner_state, (metrics, diag) = jax.lax.scan(step, runner_state, jnp.arange(NU))
        diag = jax.tree.map(lambda x: x[::K], diag)
        return {"metrics": metrics, "diag": diag}

    return train


def _global_norm(tree):
    return jnp.sqrt(sum(jnp.sum(jnp.square(x)) for x in jax.tree_util.tree_leaves(tree)))


def _random_policy_obs(env, env_params, rng, config, n_steps: int = 16):
    """A fixed batch of NUM_ENVS * n_steps observations from a random policy."""
    n = config["NUM_ENVS"]
    rng, _rng = jax.random.split(rng)
    obs, state = jax.vmap(env.reset, in_axes=(0, None))(jax.random.split(_rng, n), env_params)
    num_actions = env.action_space(env_params).n

    def step(carry, _):
        obs, state, rng = carry
        rng, ra, rs = jax.random.split(rng, 3)
        a = jax.random.randint(ra, (n,), 0, num_actions)
        obs2, state, _, _, _, _ = jax.vmap(env.step, in_axes=(0, 0, 0, None))(
            jax.random.split(rs, n), state, a, env_params
        )
        return (obs2, state, rng), obs

    _, all_obs = jax.lax.scan(step, (obs, state, rng), None, n_steps)
    return all_obs.reshape((-1, all_obs.shape[-1]))


def score_from_metrics(ep_return_sum, ep_count, score_updates: int):
    """Mean return of episodes finished in the last ``score_updates`` updates.

    Works on numpy arrays with a leading seed axis: (S, U) -> (S,).
    """
    import numpy as np

    s = np.asarray(ep_return_sum)[..., -score_updates:].sum(-1)
    c = np.asarray(ep_count)[..., -score_updates:].sum(-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(c > 0, s / np.maximum(c, 1), np.nan)
