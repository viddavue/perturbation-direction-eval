"""Provenance for the decomposition experiment: git, environment, code/input/output hashes."""

from __future__ import annotations

import hashlib
import json
import pathlib
import platform
import subprocess
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def sha256(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True).stdout.strip()


def main():
    import matplotlib, numpy, pandas, pyarrow, scipy, sklearn
    prov = {
        "experiment": "decomposition",
        "written": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "question": "AITHYRA-style component attribution of scLDM/kNN/transfer/operator predictions and "
                    "the HepG2 calibration-size curve for interaction (gamma) recovery",
        "git": {"repo": str(ROOT), "commit": git("rev-parse", "HEAD"),
                "note": "reuses ../zo1_operator outputs (same working tree)"},
        "environment": {"python": sys.version.split()[0], "platform": platform.platform(),
                        "numpy": numpy.__version__, "pandas": pandas.__version__, "scipy": scipy.__version__,
                        "scikit-learn": sklearn.__version__, "pyarrow": pyarrow.__version__,
                        "matplotlib": matplotlib.__version__},
        "code_sha256": {p.name: sha256(p) for p in sorted(HERE.glob("*.py"))},
        "inputs": {
            "fetch_manifest": sha256(HERE / "data/FETCH_MANIFEST.json"),
            "tensor_sanity": {v: sha256(HERE / f"tensor_{v}_sanity.json") for v in ("filtered", "all")
                              if (HERE / f"tensor_{v}_sanity.json").exists()},
            "zo1_inputs_manifests": {p.name: sha256(p) for p in sorted((HERE.parent / "zo1_operator/data").glob("inputs_*.manifest.json"))},
            "reference_aithyra": sha256(HERE / "REFERENCE_AITHYRA.md"),
        },
        "gates": {},
        "outputs_sha256": {},
    }
    for g in list(HERE.glob("calibration_gates_*.json")) + [HERE / "tables/tables_gate_placeholder.json"]:
        if g.exists():
            prov["gates"][g.name] = json.loads(g.read_text())
    zo1_gate = HERE.parent / "zo1_operator/logs/gate_result.json"
    if zo1_gate.exists():
        prov["gates"]["zo1_operator_gate3"] = json.loads(zo1_gate.read_text())
    for pat in ("tables/*.csv", "figures/*.png", "tensor_*_sanity.json"):
        for p in sorted(HERE.glob(pat)):
            prov["outputs_sha256"][str(p.relative_to(HERE))] = sha256(p)
    out = HERE / "provenance.json"
    out.write_text(json.dumps(prov, indent=1))
    print(f"wrote {out} ({out.stat().st_size/1e3:.0f} kB)")


if __name__ == "__main__":
    main()
