"""Random-policy score per game: mean return of 100 episodes, uniform random actions.

    python scripts/random_scores.py [--episodes 100] [--out results/random_scores.json]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import gymnax
import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from muonppo.run import versions  # noqa: E402

GAMES = ["Breakout-MinAtar", "SpaceInvaders-MinAtar", "Asterix-MinAtar"]
SEED = 12345


def episode_returns(game: str, n: int, seed: int):
    env, params = gymnax.make(game)
    n_actions = env.action_space(params).n
    max_steps = int(params.max_steps_in_episode)

    def one(rng):
        rng, r = jax.random.split(rng)
        _, state = env.reset(r, params)

        def body(carry, _):
            state, rng, ret, alive = carry
            rng, ra, rs = jax.random.split(rng, 3)
            a = jax.random.randint(ra, (), 0, n_actions)
            _, state, rew, term, trunc, _ = env.step(rs, state, a, params)
            ret = ret + rew * alive
            alive = alive * (1.0 - jnp.logical_or(term, trunc))
            return (state, rng, ret, alive), None

        (_, _, ret, alive), _ = jax.lax.scan(
            body, (state, rng, 0.0, 1.0), None, max_steps + 1
        )
        return ret, alive

    rets, alive = jax.jit(jax.vmap(one))(jax.random.split(jax.random.PRNGKey(seed), n))
    assert float(jnp.max(alive)) == 0.0, "an episode did not finish"
    return np.asarray(rets)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--out", default="results/random_scores.json")
    args = ap.parse_args()
    out = {"episodes": args.episodes, "seed": SEED, "games": {}, "versions": versions(),
           "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    for g in GAMES:
        r = episode_returns(g, args.episodes, SEED)
        out["games"][g] = {"mean": float(r.mean()), "std": float(r.std(ddof=1)),
                           "sem": float(r.std(ddof=1) / np.sqrt(len(r))), "returns": r.tolist()}
        print(f"{g}: {r.mean():.3f} +- {r.std(ddof=1) / np.sqrt(len(r)):.3f} (sem)")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
