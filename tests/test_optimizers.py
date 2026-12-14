import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from optax.contrib import scale_by_muon

from muonppo.networks import ActorCritic
from muonppo.optimizers import (
    CONDITIONS,
    MUON_TOWERS,
    label_params,
    make_optimizer,
    muon_reference_update,
    newton_schulz_reference,
    path_str,
)


def _params(obs_dim=400, n_actions=5, width=64):
    return ActorCritic(n_actions, width=width).init(jax.random.PRNGKey(0), jnp.zeros(obs_dim))


def _labels(params, condition):
    flat = jax.tree_util.tree_flatten_with_path(label_params(params, condition))[0]
    leaves = jax.tree_util.tree_leaves(params)
    return [(path_str(p), lab, leaf) for (p, lab), leaf in zip(flat, leaves)]


def test_parameter_names_are_stable():
    names = {n for n, _, _ in _labels(_params(), "adam")}
    expected = {
        f"params/{t}/{l}/{k}"
        for t in ("actor", "critic")
        for l in ("hidden_0", "hidden_1", "head")
        for k in ("kernel", "bias")
    }
    assert names == expected


@pytest.mark.parametrize("condition", CONDITIONS)
@pytest.mark.parametrize("obs_dim,width", [(400, 64), (600, 256), (4, 1024)])
def test_labels(condition, obs_dim, width):
    rows = _labels(_params(obs_dim, 4, width), condition)
    print(f"\n[{condition}, obs={obs_dim}, W={width}]")
    for name, lab, leaf in rows:
        print(f"  {name:32s} {str(leaf.shape):14s} {lab}")
    towers = MUON_TOWERS[condition]
    for name, lab, leaf in rows:
        is_head = "/head/" in name
        is_bias = name.endswith("bias")
        if is_head or is_bias or leaf.ndim != 2:
            assert lab != "muon", f"{name} must never be Muon"
        tower = name.split("/")[1]
        should_be_muon = (not is_head) and name.endswith("kernel") and tower in towers
        assert (lab == "muon") == should_be_muon, (name, lab)
        if lab != "muon":
            assert lab == ("adamw" if condition == "adamw" else "adam")
    # The exact towers for the two ablations.
    muon_names = {n for n, l, _ in rows if l == "muon"}
    if condition == "muon_critic":
        assert muon_names == {"params/critic/hidden_0/kernel", "params/critic/hidden_1/kernel"}
    if condition == "muon_actor":
        assert muon_names == {"params/actor/hidden_0/kernel", "params/actor/hidden_1/kernel"}
    if condition == "muon":
        assert len(muon_names) == 4
    if condition in ("adam", "adamw"):
        assert not muon_names


def test_newton_schulz_close_to_orthogonal():
    for shape in [(64, 64), (400, 256), (256, 1024)]:
        g = jax.random.normal(jax.random.PRNGKey(1), shape)
        # Optax's step, one call, momentum state empty -> orthogonalized gradient.
        tx = scale_by_muon()
        upd, _ = tx.update(g, tx.init(g))
        sv = np.linalg.svd(np.asarray(upd), compute_uv=False)
        assert sv.max() < 1.5, (shape, sv.max())
        assert abs(np.median(sv) - 1.0) < 0.25, (shape, np.median(sv))
        # 5 NS steps cannot lift near-zero singular values, and a square Gaussian
        # matrix has a few of them. Require the bulk to be near 1, and all of them
        # for rectangular matrices (whose smallest singular value is bounded away
        # from zero).
        assert np.mean(sv > 0.5) >= 0.95, (shape, np.sort(sv)[:5])
        if shape[0] != shape[1]:
            assert sv.min() > 0.5, (shape, sv.min())
        # The raw gradient is far from orthogonal.
        sv_raw = np.linalg.svd(np.asarray(g), compute_uv=False)
        assert sv_raw.max() > 5.0


def test_optax_muon_matches_reference():
    gs = [jax.random.normal(jax.random.PRNGKey(i), (32, 48)) for i in range(4)]
    tx = scale_by_muon(beta=0.95, nesterov=True)
    state = tx.init(gs[0])
    for g in gs:
        upd, state = tx.update(g, state)
    ref = muon_reference_update(gs)
    np.testing.assert_allclose(np.asarray(upd), np.asarray(ref), atol=2e-3)
    ref1 = newton_schulz_reference(gs[0])
    assert ref1.shape == gs[0].shape


def test_optimizer_routes_updates():
    """In 'muon_critic', critic hidden kernels get -lr*orth(grad); the rest get Adam."""
    params = _params(400, 5, 64)
    grads = jax.tree.map(lambda x: 1e-3 * jax.random.normal(jax.random.PRNGKey(3), x.shape), params)
    tx = make_optimizer("muon_critic", 1e-3, 1e-2, max_grad_norm=1e9)
    upd, _ = tx.update(grads, tx.init(params), params)
    adam = optax.adam(1e-3, eps=1e-5)
    upd_adam, _ = adam.update(grads, adam.init(params), params)

    k = grads["params"]["critic"]["hidden_1"]["kernel"]
    expect = -1e-2 * newton_schulz_reference(k)  # 64x64: shape scale = 1
    got = upd["params"]["critic"]["hidden_1"]["kernel"]
    np.testing.assert_allclose(np.asarray(got), np.asarray(expect), atol=1e-4)
    for path in [("actor", "hidden_0", "kernel"), ("critic", "head", "kernel"), ("critic", "hidden_0", "bias")]:
        a = upd["params"][path[0]][path[1]][path[2]]
        b = upd_adam["params"][path[0]][path[1]][path[2]]
        np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=1e-5, atol=1e-9)
