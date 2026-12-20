"""Reconstruct missing direction-matched controls for the original ten sites."""

import torch
from local_pair_score import ROOT, OUT, read, require, sha, verify
from local_pair import LocalPair
from natural_trial import now, dump, code_identity, environment, rgb


def main():
    code = code_identity()
    require(code["commit"] and not code["dirty"], "working tree")
    verify("dev_")
    torch.use_deterministic_algorithms(True)
    info = read(OUT / "dev_run.json")
    require(
        all(v == info["environment"][k] for k, v in environment().items()),
        "environment",
    )
    out = dict(
        code=code,
        start=now(),
        source=sha(ROOT / "scripts/box_rank_dev.py"),
        run=sha(OUT / "dev_run.json"),
        cases=[],
    )
    detector = LocalPair()
    for c in read(OUT / "dev_manifest.json"):
        pair = []
        for k in ("ok", "good"):
            file = ROOT / "reports/localpair/dev" / f"{c['id']}_{k}.png"
            require(sha(file) == c[k]["sha256"], "frame")
            pair.append(detector.extract(rgb(file)))
        out["cases"].append(dict(id=c["id"], feats=detector.features(*pair)))
    out["end"] = now()
    dump(OUT.with_name("box-rank") / "development.json", out)


if __name__ == "__main__":
    main()
