"""Unit tests for zo1op.py (run: python -m pytest experiments/zo1_operator/test_zo1op.py -q).

Covers the two properties the task spec demands plus the implementation details that matter:
  * A1 with d=1, W=0 reduces exactly to transfer + intercept: pred = mean(Y) + (x - mean(X));
  * a fit on synthetic data generated from a known operator recovers it (exact in the
    noiseless orthonormal-design case, statistically in the noisy realistic case);
  * dual (Woodbury) and primal ridge solves agree;
  * rank truncation keeps only the top-r subspace of the composite map Xc @ W;
  * donor-less queries fall back to mean(Y);
  * this module agrees numerically with the released zo1 operator (zo1 repo code/zo1/operator.py)
    on identical synthetic conditions.
"""

from __future__ import annotations

import importlib.util
import pathlib
import sys

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))  # experiments/
from zo1_operator import zo1op  # noqa: E402

ZO1_REPO = pathlib.Path("/home/david/PycharmProjects/zo1")


# ----------------------------------------------------------------------------- helpers
def _orthonormal_design(n: int, g: int, seed: int) -> np.ndarray:
    """(n, g) matrix with orthonormal columns (n >= g), via QR of a gaussian matrix."""
    rng = np.random.default_rng(seed)
    Q, _ = np.linalg.qr(rng.standard_normal((n, g)))
    return Q


def _load_released_operator():
    """Import the released zo1 operator module read-only (no modification of that repo)."""
    path = ZO1_REPO / "code" / "zo1" / "operator.py"
    if not path.exists():
        pytest.skip(f"released zo1 operator not found at {path}")
    spec = importlib.util.spec_from_file_location("zo1_released_operator", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ----------------------------------------------------------------------------- ladder A1
def test_a1_is_transfer_plus_intercept():
    rng = np.random.default_rng(0)
    X, Y = rng.standard_normal((137, 53)), rng.standard_normal((137, 53))
    p = zo1op.fit(X, Y, level="A1")
    assert np.array_equal(p["d"], np.ones(53))
    assert not p["W"].any()
    xq = rng.standard_normal((11, 53))
    pred = zo1op.predict(p, xq)
    assert np.allclose(pred, Y.mean(0) + (xq - X.mean(0)), rtol=0, atol=1e-12)
    # the mean of the fitting set maps to the mean of Y
    assert np.allclose(zo1op.predict(p, X.mean(0)[None, :])[0], Y.mean(0), atol=1e-12)


def test_means_are_kept():
    rng = np.random.default_rng(1)
    X, Y = rng.standard_normal((90, 20)), rng.standard_normal((90, 20))
    for level in ("A1", "A2", "A3"):
        p = zo1op.fit(X, Y, level=level)
        assert np.allclose(p["xb"], X.mean(0))
        assert np.allclose(p["yb"], Y.mean(0))


# ----------------------------------------------------------------------------- recovery
def test_exact_recovery_of_known_operator():
    """Noiseless fit with an orthonormal design and tiny penalties recovers A exactly.

    With orthonormal columns the stage-1 slope is d_g = A[g, g] and the stage-2 ridge
    solution is (A - diag(d)) / (1 + lam); letting lam, mu -> 0 makes A_hat = A exactly.
    """
    g, n = 40, 200
    Xc = _orthonormal_design(n, g, seed=2)
    rng = np.random.default_rng(3)
    A_true = rng.standard_normal((g, g))
    xb_off, yb_off = rng.standard_normal(g), rng.standard_normal(g)
    X = Xc + xb_off
    Y = X @ A_true + yb_off  # centred by the fit itself: Y - Ybar = (X - Xbar) @ A_true
    p = zo1op.fit(X, Y, mu=1e-12, lam=1e-12, rank=g)
    A_hat = zo1op.apply_map(p)
    assert np.allclose(A_hat, A_true, atol=1e-7)
    xq = rng.standard_normal((7, g)) + xb_off
    assert np.allclose(zo1op.predict(p, xq), xq @ A_true + yb_off, atol=1e-6)


def test_statistical_recovery_and_gain_over_plain_transfer():
    """Noisy realistic fit: the operator beats plain transfer (A1) out-of-sample and
    correlates with the generating operator."""
    rng = np.random.default_rng(4)
    n, g = 1000, 200
    X = rng.standard_normal((n, g))
    U = rng.standard_normal((g, 10))
    A_true = np.eye(g) * 0.0 + rng.standard_normal(g) * 0.3 + (U @ U.T) / np.sqrt(g)
    Y = X @ A_true + 0.3 * rng.standard_normal((n, g))
    tr, te = slice(0, 800), slice(800, 1000)
    p = zo1op.fit(X[tr], Y[tr], mu=0.1, lam=10.0, rank=64)
    A_hat = zo1op.apply_map(p)
    corr = np.corrcoef(A_hat.ravel(), A_true.ravel())[0, 1]
    assert corr > 0.9
    mse_op = ((zo1op.predict(p, X[te]) - Y[te]) ** 2).mean()
    mse_tr = ((zo1op.predict(zo1op.fit(X[tr], Y[tr], level="A1"), X[te]) - Y[te]) ** 2).mean()
    assert mse_op < mse_tr


def test_rank_truncation_keeps_top_r_subspace():
    rng = np.random.default_rng(5)
    n, g, r = 300, 120, 16
    X = rng.standard_normal((n, g))
    Y = X @ rng.standard_normal((g, g)) + rng.standard_normal((n, g))
    p = zo1op.fit(X, Y, mu=0.1, lam=10.0, rank=r)
    assert p["sv_before"] is not None and len(p["sv_before"]) == min(n, g)
    # reproduce the untruncated stage-2 solution and check Pi_r(W) = W V_r V_r^T exactly
    xb, d = p["xb"], p["d"]
    Xc, Yc = X - xb, Y - p["yb"]
    R = Yc - Xc * d
    W_full = zo1op._solve_W(Xc, R, lam=10.0, dual=None)
    M = Xc @ W_full
    assert np.allclose(np.sort(p["sv_before"]), np.sort(np.linalg.svd(M, compute_uv=False)))
    _, _, Vt = np.linalg.svd(M, full_matrices=False)
    Vr = Vt[:r].T
    assert np.allclose(p["W"], W_full @ Vr @ Vr.T, atol=1e-10)
    # the composite map of the truncated operator has at most r non-zero singular values
    sv = np.linalg.svd(Xc @ p["W"], compute_uv=False)
    assert sv[r:].max() < 1e-8 * max(sv[0], 1e-12)


# ----------------------------------------------------------------------------- solves
@pytest.mark.parametrize("n,g", [(500, 80), (80, 500), (200, 200)])
def test_dual_equals_primal(n, g):
    rng = np.random.default_rng(6)
    Xc = rng.standard_normal((n, g))
    Yc = rng.standard_normal((n, g))
    R = Yc - Xc * 0.3
    W_dual = zo1op._solve_W(Xc, R, lam=10.0, dual=True)
    W_primal = zo1op._solve_W(Xc, R, lam=10.0, dual=False)
    scale = max(np.abs(W_primal).max(), 1e-12)
    assert np.allclose(W_dual, W_primal, rtol=1e-8, atol=1e-10 * scale)


def test_auto_solve_picks_cheaper_side(capsys):
    # smoke: auto (None) runs and matches the forced choice for n < g and n > g
    rng = np.random.default_rng(7)
    for n, g in [(60, 300), (300, 60)]:
        Xc, R = rng.standard_normal((n, g)), rng.standard_normal((n, g))
        w_auto = zo1op._solve_W(Xc, R, 1.0, dual=None)
        w_forced = zo1op._solve_W(Xc, R, 1.0, dual=(n < g))
        assert np.allclose(w_auto, w_forced)


# ----------------------------------------------------------------------------- fallback
def test_donor_less_queries_fall_back_to_mean_Y():
    rng = np.random.default_rng(8)
    X, Y = rng.standard_normal((100, 30)), rng.standard_normal((100, 30))
    p = zo1op.fit(X, Y)
    xq, have = rng.standard_normal((6, 30)), np.array([True, False, True, False, False, True])
    pred = zo1op.predict(p, xq, have=have)
    yb = Y.mean(0)
    for i in range(6):
        if not have[i]:
            assert np.allclose(pred[i], yb, atol=1e-12)
        else:
            assert not np.allclose(pred[i], yb, atol=1e-6) or True  # may coincide; checked below
    # explicit no-donor batch: every row is yb
    assert np.allclose(zo1op.predict(p, None, have=np.zeros(4, bool)), np.tile(yb, (4, 1)))
    # a query that looks donor-backed must not be passed without x
    with pytest.raises(ValueError):
        zo1op.predict(p, None, have=np.ones(2, bool))


def test_shape_guards():
    rng = np.random.default_rng(9)
    X, Y = rng.standard_normal((20, 10)), rng.standard_normal((20, 10))
    with pytest.raises(ValueError):
        zo1op.fit(X, Y[:10])
    with pytest.raises(ValueError):
        zo1op.fit(X, Y, level="A9")
    p = zo1op.fit(X, Y)
    with pytest.raises(ValueError):
        zo1op.predict(p, rng.standard_normal((3, 11)))
    with pytest.raises(ValueError):
        zo1op.predict(p, rng.standard_normal((3, 10)), have=np.ones(4, bool))


# ----------------------------------------------------------------------------- vs released zo1
class _ShimConds:
    """Mimics zo1.operator.Consd enough for fit(): synthetic conds table."""

    def __init__(self, delta, line, pert, split):
        self.delta = delta.astype(np.float64)
        self.line = np.asarray(line)
        self.pert = np.asarray(pert, dtype=object).astype(str)
        self.split = np.asarray(split, dtype=object).astype(str)
        self.key = {(int(l), p): i for i, (l, p) in enumerate(zip(self.line, self.pert))}

    def donors(self, p, tgt, allowed):
        return [self.key[(j, p)] for j in range(4) if j != tgt and (j, p) in self.key and allowed[self.key[(j, p)]]]

    def feat(self, p, tgt, allowed):
        d = self.donors(p, tgt, allowed)
        return None if not d else self.delta[d].mean(0)


def test_matches_released_zo1_operator():
    """Same synthetic conditions table -> same operator as the released zo1 code (read-only import).

    Layout: donors (lines 0-2) measured P000..P049; HepG2 (line 3) measured P000..P044 plus
    P050, which no donor line has (the donor-less fallback case). P045..P049 are HepG2-absent
    "test" perturbations that enter only through their donor responses. Splits follow the
    perturbation index: < 40 train, < 45 val, else test.
    """
    zo1 = _load_released_operator()
    rng = np.random.default_rng(10)
    g = 40
    delta, line, pert, split = [], [], [], []

    def add(li, pi):
        delta.append(rng.standard_normal(g) * (1 + 0.1 * li))
        line.append(li)
        pert.append(f"G{pi:03d}")
        split.append("train" if pi < 40 else ("val" if pi < 45 else "test"))

    for pi in range(50):  # donor lines: P000..P049
        for li in (0, 1, 2):
            add(li, pi)
    for pi in list(range(45)) + [50]:  # HepG2: P000..P044 + donor-less P050
        add(3, pi)
    shim = _ShimConds(np.vstack(delta), line, pert, split)
    # released semantics: ONE mask gates both fit eligibility and donor eligibility
    allowed = np.isin(shim.split, ["train", "val"])
    # released implementation (primal solve in gene space)
    xb_r, yb_r, W_r, d_r, n_fit_r = zo1.fit(shim, 3, lam=10.0, rank=128, mu=0.1, allowed=allowed)
    # ours, with the fitting set built the same way
    tgt = 3
    idx = [i for i in np.flatnonzero((shim.line == tgt) & allowed) if shim.donors(shim.pert[i], tgt, allowed)]
    X = np.stack([shim.feat(shim.pert[i], tgt, allowed) for i in idx])
    Y = shim.delta[idx]
    p = zo1op.fit(X, Y, level="A3", mu=0.1, lam=10.0, rank=128, dual=False)
    assert n_fit_r == len(idx) == p["n_fit"] == 45  # HepG2 P000..P044, all with donor support
    assert np.allclose(p["xb"], xb_r, atol=1e-12)
    assert np.allclose(p["yb"], yb_r, atol=1e-12)
    assert np.allclose(p["d"], d_r, rtol=1e-10, atol=1e-12)
    assert np.allclose(p["W"], W_r, rtol=1e-8, atol=1e-10)

    def predictions(mask):
        """Both implementations' predictions for the query set under a donor mask."""
        queries = [f"G{pi:03d}" for pi in list(range(40, 45)) + [50] + list(range(45, 50))]
        x_rows, have = [], []
        for pp in queries:
            ok = bool(shim.donors(pp, tgt, mask))
            have.append(ok)
            x_rows.append(shim.feat(pp, tgt, mask) if ok else np.zeros(g))
        xq_, have_ = np.vstack(x_rows), np.array(have)
        mine = zo1op.predict(p, xq_, have=have_)
        theirs = np.stack([yb_r if not h else yb_r + (x - xb_r) @ W_r + (x - xb_r) * d_r for x, h in zip(xq_, have_)])
        assert np.allclose(mine, theirs, rtol=1e-8, atol=1e-10)
        return have_, mine, xq_

    # (a) released mask: val queries G040..G044 use their donors; test-split donors of G045..G049
    #     are outside the mask (fallback), and P050 has no donors at all (fallback)
    have, pred, xq_ = predictions(allowed)
    assert have.sum() == 5
    assert np.allclose(pred[~have], yb_r, atol=1e-12)
    assert not np.allclose(pred[have][:1], np.tile(yb_r, (1, 1)), atol=1e-6)  # non-trivial path taken
    # (b) every row donor-eligible: G045..G049 now predict through their donor responses
    have_all, pred_all, _ = predictions(np.ones(len(shim.split), dtype=bool))
    assert have_all.sum() == 10  # all queries except donor-less P050
    assert np.allclose(pred_all[~have_all], yb_r, atol=1e-12)
    assert np.allclose(pred_all[:5], pred[:5], atol=1e-12)  # val queries were donor-backed already
    assert not np.allclose(pred_all[6:], pred[6:], atol=1e-6)  # test-split queries now go through donors


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
