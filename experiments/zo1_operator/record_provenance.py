"""Record provenance for the Zo-1 operator experiment: git state, environment, input/output hashes.

Writes provenance.json next to this script. Run last (after tables/figures exist).
"""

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


def lib_versions() -> dict[str, str]:
    import numpy, pandas, scipy, sklearn, pyarrow, matplotlib
    return {"python": sys.version.split()[0], "platform": platform.platform(),
            "numpy": numpy.__version__, "pandas": pandas.__version__, "scipy": scipy.__version__,
            "scikit-learn": sklearn.__version__, "pyarrow": pyarrow.__version__,
            "matplotlib": matplotlib.__version__}


def main():
    prov = {
        "experiment": "zo1_operator",
        "written": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "question": "Does the closed-form Zo-1 transport operator beat kNN / transfer / scLDM on the "
                    "HepG2 held-out knockdown benchmark (three repo evaluations)?",
        "git": {"repo": str(ROOT), "commit": git("rev-parse", "HEAD"), "branch": git("rev-parse", "--abbrev-ref", "HEAD"),
                "dirty_tracked": [l for l in git("status", "--porcelain").splitlines() if not l.startswith("??")],
                "note": "the frozen tables in results/ were generated from commit 108a8c6 (student03); "
                        "gate 3 proves the local checkout reproduces their per-knockdown scores"},
        "environment": lib_versions(),
        "code_sha256": {p.name: sha256(p) for p in sorted(HERE.glob("*.py"))},
        "config": {"selection_rule": sha256(HERE / "config/selection_rule.md"),
                   "frozen_eval_config": sha256(ROOT / "experiments/configs/perturbation_direction/replogle_raw_eval.yaml"),
                   "split_json": sha256(ROOT / "experiments/perturbation_direction/data/splits/replogle_val60.json")},
        "data_inputs_sha256": {},
        "gates": {},
        "key_outputs_sha256": {},
        "stages": {},
    }
    for mf in sorted((HERE / "data").glob("inputs_*.manifest.json")):
        m = json.loads(mf.read_text())
        prov["data_inputs_sha256"][mf.name] = m.get("inputs_sha256", {})
        prov["gates"][mf.stem] = m.get("gates", {})
        prov["gates"][mf.stem]["counts"] = m.get("counts", {})
    g = HERE / "logs/gate_result.json"
    if g.exists():
        prov["gates"]["gate_filtered_test"] = json.loads(g.read_text())
    tg = HERE / "results/tables_gates.json"
    if tg.exists():
        prov["gates"]["tables"] = json.loads(tg.read_text())
    for pat in ("results/tables/*.csv", "results/tables/*.md", "results/figures/*.png",
                "selection/*.json", "results/per_knockdown_scores_merged.csv"):
        for p in sorted(HERE.glob(pat)):
            prov["key_outputs_sha256"][str(p.relative_to(HERE))] = sha256(p)
    for marker in sorted((HERE / "logs").glob("*.done")):
        prov["stages"][marker.stem] = marker.read_text().strip().splitlines()[0]
    out = HERE / "provenance.json"
    out.write_text(json.dumps(prov, indent=1))
    print(f"wrote {out} ({out.stat().st_size/1e3:.0f} kB); commit {prov['git']['commit'][:12]}")


if __name__ == "__main__":
    main()
