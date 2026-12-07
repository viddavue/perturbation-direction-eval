"""Zo-1-style closed-form transport operator (arXiv 2612.04139, Eqs. 7-9), benchmark-flavoured.

Setting (target context c = HepG2, donor contexts = K562/RPE1/Jurkat):

    x(p)   donor analogue of perturbation p: uniform mean of delta(c', p) over the donor
           contexts in which p was measured (knockdown-filtered cells, CP10k log1p space)
    Y(p)   delta(c, p), the target-context effect we want to predict

Fit on the target-context TRAINING perturbations that have >= 1 donor measurement:

    centre both matrices on the fitting set (keep the means):  Xc = X - Xbar, Yc = Y - Ybar
    stage 1 (per-gene diagonal rescale, ridge penalty mu):
        d_g = sum_i Xc[i,g] Yc[i,g] / (sum_i Xc[i,g]^2 + mu)
    residual:
        R = Yc - Xc (*) d            (broadcast d over rows; i.e. Xc @ diag(d))
    stage 2 (ridge on the residual, penalty lam):
        W = (Xc^T Xc + lam I)^-1 Xc^T R
        solved in the dual/Woodbury form W = Xc^T (Xc Xc^T + lam I)^-1 R when n_fit < n_genes
        (algebraically identical; see tests)
    low-rank truncation of the transport map:
        M = Xc W,  M = U S Vt (thin SVD),  V_r = Vt[:r].T,  Pi_r(W) = W V_r V_r^T
    operator:
        A = diag(d) + Pi_r(W)
        prediction for a query with donor analogue x:  mu_hat = A (x - Xbar) + Ybar
        (row-vector convention: pred = (x - Xbar) @ A + Ybar)

A perturbation whose donor analogue is missing (measured in no donor context after the
knockdown filter) falls back to mu_hat = Ybar; the caller passes the mask (``have``).

Ladder levels used by the benchmark (all share this code path):

    A1  d := 1, W := 0                  ->  pred = Ybar + (x - Xbar)   ("transfer + intercept")
    A2  stage 1 only (W := 0)           ->  per-gene ridge rescale of the donor analogue
    A3  full operator                   ->  diag(d) + Pi_r(W)

Paper defaults: mu = 0.1, lam = 10, r = 128. These match the released zo1 code
(zo1/code/zo1/operator.py: fit(lam=10.0, rank=128, mu=0.1)); ``test_zo1op.py`` checks this
module against that implementation on identical synthetic conditions.

Differences from the released zo1 operator (deliberate, see NOTES.md):
  * this module fits on the benchmark's split (TRAIN perturbations of the target line only)
    instead of refitting on train+val; validation/test responses never enter the fit;
  * queries without donor support return Ybar explicitly and are counted/reported;
  * the dual (Woodbury) solve is available and unit-tested against the primal solve.
"""

from __future__ import annotations

import numpy as np

MU_DEFAULT = 0.1
LAM_DEFAULT = 10.0
RANK_DEFAULT = 128


def _solve_W(Xc: np.ndarray, R: np.ndarray, lam: float, dual: bool | None = None) -> np.ndarray:
    """Ridge solution W of min ||R - Xc W||^2 + lam ||W||^2_F, shape (n_genes, n_genes).

    dual=None picks the cheaper side automatically (dual when n_fit < n_genes).
    Identity: (Xc^T Xc + lam I)^-1 Xc^T = Xc^T (Xc Xc^T + lam I)^-1.
    """
    n, g = Xc.shape
    if dual is None:
        dual = n < g
    if dual:
        # W = Xc^T (Xc Xc^T + lam I)^-1 R   -> solve the n x n system
        Gram = Xc @ Xc.T
        Gram[np.diag_indices_from(Gram)] += lam
        alpha = np.linalg.solve(Gram, R)  # (n, g)
        return Xc.T @ alpha
    Gram = Xc.T @ Xc
    Gram[np.diag_indices_from(Gram)] += lam
    return np.linalg.solve(Gram, Xc.T @ R)


def fit(
    X: np.ndarray,
    Y: np.ndarray,
    *,
    level: str = "A3",
    mu: float = MU_DEFAULT,
    lam: float = LAM_DEFAULT,
    rank: int = RANK_DEFAULT,
    dual: bool | None = None,
) -> dict:
    """Fit the operator on (X, Y) rows of the fitting set.

    Parameters
    ----------
    X : (n_fit, n_genes) donor analogues x(p) of the fitting-set perturbations.
    Y : (n_fit, n_genes) target-context effects delta(c, p) of the same perturbations.
    level : "A1" (d=1, W=0), "A2" (stage 1 only), "A3" (full operator).
    mu, lam, rank : stage-1 penalty, stage-2 penalty, truncation rank (paper defaults above).
    dual : force the dual/primal ridge solve; None = auto (see ``_solve_W``).

    Returns
    -------
    dict with keys xb, yb (kept column means), d (n_genes,), W (n_genes, n_genes),
    level, mu, lam, rank, n_fit, and diagnostics (singular values of Xc @ W before
    truncation, n_truncated).
    """
    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    if X.shape != Y.shape:
        raise ValueError(f"X and Y must have the same shape, got {X.shape} and {Y.shape}")
    if X.ndim != 2:
        raise ValueError("X and Y must be 2-D (n_fit, n_genes)")
    if level not in ("A1", "A2", "A3"):
        raise ValueError(f"unknown level {level!r}")
    n, g = X.shape
    xb, yb = X.mean(axis=0), Y.mean(axis=0)
    Xc, Yc = X - xb, Y - yb

    params = {"xb": xb, "yb": yb, "level": level, "mu": mu, "lam": lam, "rank": rank, "n_fit": n,
              "n_genes": g, "sv_before": None, "n_truncated": 0}

    if level == "A1":
        params.update(d=np.ones(g), W=np.zeros((g, g)))
        return params

    # stage 1: per-gene diagonal rescale (ridge)
    d = (Xc * Yc).sum(axis=0) / ((Xc * Xc).sum(axis=0) + mu)
    params["d"] = d
    if level == "A2":
        params["W"] = np.zeros((g, g))
        return params

    # stage 2: ridge on the residual, then low-rank truncation of the composite map
    R = Yc - Xc * d  # broadcast d over rows == Xc @ diag(d)
    W = _solve_W(Xc, R, lam, dual=dual)
    M = Xc @ W
    sv = np.linalg.svd(M, compute_uv=False)
    params["sv_before"] = sv
    r_eff = min(rank, M.shape[1]) if rank is not None else M.shape[1]
    if rank is not None and rank < min(n, g):
        _, _, Vt = np.linalg.svd(M, full_matrices=False)
        V = Vt[:rank].T
        W = W @ V @ V.T
        params["n_truncated"] = g - rank
    params["W"] = W
    return params


def predict(params: dict, x_query: np.ndarray | None = None, *, have: np.ndarray | None = None) -> np.ndarray:
    """Predict target-context effects for queries.

    Parameters
    ----------
    params : output of ``fit``.
    x_query : (n_q, n_genes) donor analogues, or None when ``have`` flags every query as
              donor-less (then all predictions are the fitting-set mean yb).
    have : (n_q,) bool mask; queries without donor support fall back to yb (the mean of Y
           over the fitting set), as in the released zo1 operator.

    Returns
    -------
    (n_q, n_genes) predicted effects delta_hat(c, p).
    """
    xb, yb, d, W = params["xb"], params["yb"], params["d"], params["W"]
    g = d.shape[0]
    if x_query is None:
        if have is not None and have.any():
            raise ValueError("x_query required for queries with donor support")
        n_q = 0 if have is None else int(have.shape[0])
        return np.tile(yb, (n_q, 1))
    x_query = np.atleast_2d(np.asarray(x_query, dtype=np.float64))
    if x_query.shape[1] != g:
        raise ValueError(f"query has {x_query.shape[1]} genes, operator expects {g}")
    n_q = x_query.shape[0]
    xc = x_query - xb
    out = yb + xc @ W + xc * d
    if have is not None:
        have = np.asarray(have, dtype=bool)
        if have.shape != (n_q,):
            raise ValueError("have mask must have one entry per query row")
        out[~have] = yb
    return out


def apply_map(params: dict) -> np.ndarray:
    """The operator matrix A = diag(d) + Pi_r(W), shape (n_genes, n_genes)."""
    return np.diag(params["d"]) + params["W"]
