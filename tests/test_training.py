"""Short CartPole runs: determinism, and every condition learns (sanity only)."""
import json
from functools import lru_cache
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from muonppo.optimizers import CONDITIONS
from muonppo.ppo import make_train

CFG_PATH = Path(__file__).resolve().parent.parent / "configs" / "ppo_cartpole.json"
LR_ADAM, LR_MUON = 2.5e-3, 2e-2


def _cfg(**kw):
    cfg = {k: v for k, v in json.loads(CFG_PATH.read_text()).items() if not k.startswith("_")}
    cfg.update(kw)
    return cfg


@lru_cache(maxsize=None)
def _fn(condition, total=None):
    cfg = _cfg(**({"TOTAL_TIMESTEPS": total} if total else {}))
    return jax.jit(jax.vmap(make_train(cfg, condition), in_axes=(0, None, None)))


def _run(condition, seeds, total=None):
    rngs = jax.vmap(jax.random.PRNGKey)(jnp.asarray(seeds, dtype=jnp.uint32))
    out = _fn(condition, total)(rngs, LR_ADAM, LR_MUON)
    return jax.tree.map(np.asarray, out)


def test_same_seed_identical_different_seed_differs():
    # Reuses the compiled 'muon' function from the CartPole test (same batch size).
    a = _run("muon", [7, 8])
    b = _run("muon", [7, 8])
    for k in a["metrics"]:
        np.testing.assert_array_equal(a["metrics"][k], b["metrics"][k], err_msg=k)
    for k in a["diag"]:
        np.testing.assert_array_equal(a["diag"][k], b["diag"][k], err_msg=k)
    assert not np.array_equal(a["metrics"]["value_loss"][0], a["metrics"]["value_loss"][1])


@pytest.mark.parametrize("condition", CONDITIONS)
def test_cartpole_improves(condition):
    out = _run(condition, [0, 1])
    m = out["metrics"]
    s, c = m["ep_return_sum"], m["ep_count"]
    n = max(1, s.shape[1] // 10)
    first = s[:, :n].sum() / max(c[:, :n].sum(), 1)
    last = s[:, -n:].sum() / max(c[:, -n:].sum(), 1)
    print(f"{condition}: return first 10% {first:.1f} -> last 10% {last:.1f}")
    assert last > 2 * first and last > 100, (first, last)
    for k, v in out["diag"].items():
        assert np.all(np.isfinite(v)), k
    for k, v in m.items():
        assert np.all(np.isfinite(v)), k
