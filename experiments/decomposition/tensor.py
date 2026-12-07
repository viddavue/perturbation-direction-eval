"""Balated 4-line perturbation tensor and its AITHYRA-style components (ground truth only).

Notation (deliberate, see NOTES.md): tau is THIS project's shared-response/template coefficient;
beta/gamma keep the AITHYRA meanings (beta_p = perturbation effect conserved across lines,
gamma(c,p) = line x perturbation interaction).

For a balanced perturbation set P (measured in all four lines after the version's filter) and the
shared 2,000-gene space, the pseudobulk tensor D[c, p, g] = delta(c, p, g) decomposes as

    D[c,p,:] = mu[:] + alpha_c[:] + beta_p[:] + gamma[c,p,:]        (exact, by construction)

with the classical balanced two-wayANOVA definitions (equal cell counts per line make the design
orthogonal):

    mu      = grand mean over all (c, p) pairs                    (global mean expression change)
    alpha_c = mean_p D[c,p,:] - mu                                (cell-line effect)
    beta_p  = mean_c D[c,p,:] - mu                                (conserved perturbation effect)
    gamma[c,p] = D[c,p,:] - mu - alpha_c - beta_p                 (interaction residual)

On the balanced tensor these components are mutually orthogonal under the (line, perturbation, gene)
inner product and sum back to D exactly (unit-tested).

Leave-target-out variant for target c = hepg2 (the paper's beta_p averages over ALL four lines, so
it contains gamma(hepg2,p)/4 plus the target's own noise; this variant never lets HepG2 into beta):

    T       = mean_{p in P} D[hepg2, p, :]                        (HepG2 template = mu + alpha_hepg2)
    beta-_p = mean_{c' in donors} D[c', p, :] - mean_{c' in donors, p' in P} D[c', p', :]
    gamma-_p= D[hepg2, p, :] - T - beta-_p

Usage: T, comps = build_tensor(version) -> dict of numpy arrays + pert lists; components are
post-hoc diagnostics ONLY: no fitting function anywhere may receive them (asserted by convention
in attribution.py / calibration.py: they read T/beta/gamma but every predictor is built from
train-file caches alone -- see NOTES.md leakage audit).
"""

from __future__ import annotations

import pathlib

import numpy as np
import pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
ZO1_DATA = HERE.parent / "zo1_operator" / "data"  # fetched effect caches + truth dirs (single source)
DONORS = ["k562", "rpe1", "jurkat"]
TARGET = "hepg2"
LINES = [*DONORS, TARGET]


def load_delta_sources(version: str) -> tuple[dict[str, pd.DataFrame], list[str]]:
    """Per-line effect matrices covering EVERY perturbation measured in that line.

    Donor lines: baselines' effects_<ctx>.parquet (train-file cells, >= 20 cells/pert).
    HepG2: effects_hepg2 (the 968/1479 training perts) concatenated with the truth dirs'
    delta_true.parquet (the 372 held-out perts, perturbed-in-test vs train-file controls --
    the benchmark's own ground truth). Gene space = the 2,000 model genes, metadata order.
    """
    genes = list(pd.read_parquet(ZO1_DATA / f"truth_{version}/delta_true.parquet").columns)
    lines: dict[str, pd.DataFrame] = {}
    for ctx in DONORS:
        df = pd.read_parquet(ZO1_DATA / f"baselines_{version}/effects_{ctx}.parquet")
        assert list(df.columns) == genes
        lines[ctx] = df
    hep_parts = [pd.read_parquet(ZO1_DATA / f"baselines_{version}/effects_hepg2.parquet"),
                 pd.read_parquet(ZO1_DATA / f"truth_{version}/delta_true.parquet")]
    for df in hep_parts:
        assert list(df.columns) == genes
    hepg2 = pd.concat(hep_parts)
    assert not hepg2.index.duplicated().any(), "HepG2 source overlap between train cache and truth"
    lines[TARGET] = hepg2
    return lines, genes


def balanced_set(lines: dict[str, pd.DataFrame]) -> list[str]:
    """Perturbations measured in all four lines (intersection of the per-line indexes)."""
    common = set.intersection(*(set(df.index) for df in lines.values()))
    return sorted(common)


def decompose(D: np.ndarray) -> dict[str, np.ndarray]:
    """D: (4 lines, |P| perts, G genes) -> mu, alpha (4,G), beta (|P|,G), gamma (4,|P|,G)."""
    mu = D.mean(axis=(0, 1))
    alpha = D.mean(axis=1) - mu          # per line
    beta = D.mean(axis=0) - mu           # per perturbation
    gamma = D - mu - alpha[:, None, :] - beta[None, :, :]
    return {"mu": mu, "alpha": alpha, "beta": beta, "gamma": gamma}


def orthogonality_residuals(comps: dict[str, np.ndarray], D: np.ndarray) -> dict[str, float]:
    """How far the components are from exact ANOVA orthogonality/reconstruction (should be ~0).

    Inner product = sum over (line, pert, gene). Balanced design => alpha rows sum to 0 across
    lines, beta cols to 0 across perts, gamma has zero line-means and pert-means; mutual
    orthogonality then follows. We verify numerically instead of assuming.
    """
    mu, alpha, beta, gamma = comps["mu"], comps["alpha"], comps["beta"], comps["gamma"]
    flat = lambda a: a.ravel()
    recon = flat(mu + alpha[:, None, :] + beta[None, :, :] + gamma) - flat(D)
    return {
        "recon_max_abs": float(np.abs(recon).max()),
        "ip_alpha_mu": float((alpha * mu).sum()),
        "ip_beta_mu": float((beta * mu).sum()),
        "ip_gamma_mu": float((gamma * mu).sum()),
        "ip_alpha_beta": float(np.einsum("cg,pg->", alpha, beta)),
        "ip_gamma_alpha": float(np.einsum("cpg,cg->", gamma, alpha)),
        "ip_gamma_beta": float(np.einsum("cpg,pg->", gamma, beta)),
        "gamma_line_means_max": float(np.abs(gamma.mean(axis=1)).max()),
        "gamma_pert_means_max": float(np.abs(gamma.mean(axis=0)).max()),
        "scale": float(np.abs(flat(D)).max()) or 1.0,
    }


def build_tensor(version: str) -> dict:
    """Assemble everything for one data version. Returns dict with D, comps, P, lines, genes, T/beta-/gamma-."""
    lines, genes = load_delta_sources(version)
    P = balanced_set(lines)
    D = np.stack([lines[c].loc[P].to_numpy() for c in LINES], axis=0)  # (4, |P|, G), line order = LINES
    assert D.shape == (4, len(P), len(genes)) and np.isfinite(D).all()
    comps = decompose(D)
    ti = LINES.index(TARGET)
    di = [LINES.index(c) for c in DONORS]
    T = D[ti].mean(axis=0)                                     # HepG2 template (mu + alpha_hepg2)
    donor_mean = D[di].mean(axis=0)                             # (|P|, G) mean over donors
    beta_minus = donor_mean - donor_mean.mean(axis=0)           # centred on the donor grand mean
    gamma_minus = D[ti] - T - beta_minus
    # energy of the HepG2 response carried by the template direction
    t_norm2 = float(T @ T)
    proj = (D[ti] @ T) ** 2 / t_norm2                           # per-pert squared projection on T
    energy_frac = float(proj.sum() / (D[ti] ** 2).sum())
    sanity = {
        "n_balanced_perts": len(P),
        "template_norm_T": float(np.linalg.norm(T)),
        "energy_frac_in_T": energy_frac,
        "mean_pert_norm_hepg2": float(np.sqrt((D[ti] ** 2).sum(-1)).mean()),
        "ortho": orthogonality_residuals(comps, D),
    }
    return {"version": version, "lines": LINES, "genes": genes, "P": P, "D": D, "comps": comps,
            "T": T, "beta_minus": beta_minus, "gamma_minus": gamma_minus, "sanity": sanity,
            "donor_lines": DONORS}


if __name__ == "__main__":
    import json
    import sys

    for version in (sys.argv[1:] or ["filtered", "all"]):
        t = build_tensor(version)
        s = t["sanity"]
        print(f"[{version}] |P| = {s['n_balanced_perts']}  ||T|| = {s['template_norm_T']:.3f}  "
              f"HepG2 energy in T = {s['energy_frac_in_T']:.1%}  mean pert norm = {s['mean_pert_norm_hepg2']:.3f}")
        o = s["ortho"]
        print(f"    orthogonality/reconstruction (relative to max|D|): recon={o['recon_max_abs']/o['scale']:.2e} "
              f"gamma.line_means={o['gamma_line_means_max']/o['scale']:.2e} "
              f"gamma.pert_means={o['gamma_pert_means_max']/o['scale']:.2e}")
        out = HERE / f"tensor_{version}.npz"
        np.savez(out, D=t["D"].astype(np.float32), P=np.array(t["P"]), genes=np.array(t["genes"]),
                 T=t["T"], beta_minus=t["beta_minus"].astype(np.float32),
                 gamma_minus=t["gamma_minus"].astype(np.float32),
                 mu=t["comps"]["mu"], alpha=t["comps"]["alpha"], beta=t["comps"]["beta"].astype(np.float32),
                 gamma=t["comps"]["gamma"].astype(np.float32))
        print(f"    wrote {out} ({out.stat().st_size/1e6:.0f} MB) and sanity json below")
        (HERE / f"tensor_{version}_sanity.json").write_text(json.dumps(s, indent=1, default=float))
