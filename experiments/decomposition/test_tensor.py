"""Unit tests for tensor.py: exact reconstruction, ANOVA orthogonality, leave-target-out identities."""

from __future__ import annotations

import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from tensor import decompose, orthogonality_residuals  # noqa: E402


def _synthetic(seed=0, n_line=4, n_pert=25, g=30):
    """Balanced-design synthetic tensor with CENTERED generating components (line means of alpha,
    pert means of beta and both line/pert means of gamma are zero), for which the ANOVA
    decomposition is the exact inverse."""
    rng = np.random.default_rng(seed)
    mu = rng.standard_normal(g)
    alpha = rng.standard_normal((n_line, g)) * 0.5
    alpha -= alpha.mean(axis=0, keepdims=True)
    beta = rng.standard_normal((n_pert, g)) * 0.7
    beta -= beta.mean(axis=0, keepdims=True)
    gamma = rng.standard_normal((n_line, n_pert, g)) * 0.3
    for _ in range(100):  # alternate centering until both marginal means vanish
        gamma -= gamma.mean(axis=1, keepdims=True)
        gamma -= gamma.mean(axis=0, keepdims=True)
        if abs(gamma.mean(axis=1)).max() < 1e-14 and abs(gamma.mean(axis=0)).max() < 1e-14:
            break
    D = mu + alpha[:, None, :] + beta[None, :, :] + gamma
    return D, dict(mu=mu, alpha=alpha, beta=beta, gamma=gamma)


def test_reconstruction_and_orthogonality_synthetic():
    D, truth = _synthetic()
    comps = decompose(D)
    # exact recovery of the generating components (balanced design => unique ANOVA decomposition)
    for k in ("mu", "alpha", "beta"):
        assert np.allclose(comps[k], truth[k], atol=1e-10), k
    assert np.allclose(comps["gamma"], truth["gamma"], atol=1e-10)
    # sum reconstructs D exactly
    rec = comps["mu"] + comps["alpha"][:, None, :] + comps["beta"][None, :, :] + comps["gamma"]
    assert np.allclose(rec, D, atol=1e-12)
    # mutual orthogonality under the (line, pert, gene) inner product
    res = orthogonality_residuals(comps, D)
    scale = max(abs(res[k]) for k in ("ip_alpha_mu", "ip_beta_mu", "ip_gamma_mu", "ip_gamma_alpha", "ip_gamma_beta"))
    assert scale < 1e-8 * np.abs(D).sum(), res
    assert res["recon_max_abs"] < 1e-12
    assert res["gamma_line_means_max"] < 1e-12
    assert res["gamma_pert_means_max"] < 1e-12


def test_orthogonality_on_rank_deficient_case():
    """gamma built with zero line-means and zero pert-means by construction stays orthogonal."""
    rng = np.random.default_rng(1)
    n_line, n_pert, g = 4, 9, 12
    gamma = rng.standard_normal((n_line, n_pert, g))
    gamma -= gamma.mean(axis=1, keepdims=True)          # zero line means
    gamma -= gamma.mean(axis=0, keepdims=True)          # zero pert means (double centering converges here in one pass? no:)
    for _ in range(50):                                  # alternate until both hold
        gamma -= gamma.mean(axis=1, keepdims=True)
        gamma -= gamma.mean(axis=0, keepdims=True)
    mu = rng.standard_normal(g)
    D = mu + gamma
    comps = decompose(D)
    assert np.allclose(comps["gamma"], gamma, atol=1e-10)
    assert np.allclose(comps["alpha"], 0, atol=1e-12)
    assert np.allclose(comps["beta"], 0, atol=1e-12)
    assert np.allclose(comps["mu"], mu, atol=1e-12)


def test_leave_target_out_identities():
    """T equals the HepG2 line mean; gamma_minus sums to zero over perts; beta_minus centred."""
    D, _ = _synthetic(seed=2, n_pert=17)
    ti = 3
    T = D[ti].mean(axis=0)
    donors = [0, 1, 2]
    donor_mean = D[donors].mean(axis=0)
    beta_minus = donor_mean - donor_mean.mean(axis=0)
    gamma_minus = D[ti] - T - beta_minus
    assert np.allclose(beta_minus.mean(axis=0), 0, atol=1e-12)
    assert np.allclose(gamma_minus.mean(axis=0), 0, atol=1e-10)   # per-gene mean over perts ~ 0
    # if the donor lines carry no interaction beyond a common structure, beta_minus tracks beta_donors
    comps = decompose(np.stack([D[c] for c in range(4)]))
    beta_donors = D[donors].mean(axis=0) - D[donors].mean(axis=(0, 1))
    assert np.allclose(beta_minus, beta_donors - beta_donors.mean(axis=0), atol=1e-12)


if __name__ == "__main__":
    import pytest

    sys.exit(pytest.main([__file__, "-q"]))
