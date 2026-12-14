import jax.numpy as jnp
import numpy as np

from muonppo.diagnostics import dormant_fraction, grad_snr, srank


def test_grad_snr_hand_example():
    # Two parameters, M = 4 minibatch gradients.
    g1 = jnp.array([[1.0, 0.0], [3.0, 0.0], [1.0, 2.0], [3.0, 2.0]])  # (4, 2)
    g2 = jnp.array([[0.0], [0.0], [2.0], [2.0]])  # (4, 1)
    snr, sig, noise = grad_snr([g1, g2])
    # mean = (2, 1, 1); signal = 4 + 1 + 1 = 6
    # deviations per m: (-1,-1,-1), (1,-1,-1), (-1,1,1), (1,1,1) -> each ||.||^2 = 3
    assert np.isclose(sig, 6.0)
    assert np.isclose(noise, 3.0)
    assert np.isclose(snr, 2.0)


def test_grad_snr_identical_grads_is_large():
    g = jnp.ones((8, 5))
    snr, _, noise = grad_snr([g])
    assert noise == 0.0 and snr > 1e20


def test_dormant_fraction():
    # 4 neurons: mean |h| = 1, 1, 2, 0.1 -> layer mean = 1.025
    # scores: 0.976, 0.976, 1.95, 0.0976 -> one dormant (<= 0.1)
    h = jnp.array([[1.0, 1.0, 2.0, 0.1], [1.0, 1.0, 2.0, 0.1]])
    assert np.isclose(dormant_fraction(h, 0.1), 0.25)
    h_dead = jnp.array([[1.0, 0.0], [3.0, 0.0]])
    assert np.isclose(dormant_fraction(h_dead, 0.1), 0.5)


def test_srank():
    # Singular values 10, 1, 0.01, 0 (diagonal matrix).
    h = jnp.diag(jnp.array([10.0, 1.0, 0.01, 0.0]))
    # cumulative fractions: 0.9091, 0.99900, 0.99999.., 1 -> first >= 0.99 at k = 2
    assert int(srank(h, 0.01)) == 2
    assert int(srank(jnp.eye(5), 0.01)) == 5
    assert int(srank(jnp.ones((6, 3)), 0.01)) == 1
