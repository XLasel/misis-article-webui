"""Reverse the legible pair and compare with an exploratory one-frame right edge rule."""

from local_pair_score import ROOT, OUT, read, require, sha, verify, predictions
from local_pair import LocalPair, signal, getlines
from natural_trial import model, two, code_identity, environment, now, rgb, dump
import torch


def upper(features):
    frame, mask, _, _ = features
    boxes = getlines(signal(frame), mask)
    return min(
        (b for b in boxes if frame.shape[1] - b[0] - b[2] <= 3),
        key=lambda b: (b[1], b[0]),
        default=None,
    )


def run():
    verify()
    code = code_identity()
    require(code["commit"] and not code["dirty"], "dirty")
    info = read(OUT / "run.json")
    env = environment()
    require(
        all(v == info["environment"][k] for k, v in env.items()), "changed environment"
    )
    torch.use_deterministic_algorithms(True)
    detector = LocalPair()
    models = [model(j, read(ROOT / "results/price288/freeze.json")) for j in range(3)]
    require(info["legacy"] == [m[2] for m in models], "weights")
    result = dict(
        code=code,
        start=now(),
        run=sha(OUT / "run.json"),
        source=sha(ROOT / "scripts/local_pair_control.py"),
        design=sha(ROOT / "experiments/local-pair/diagnostic.md"),
        cases=[],
    )
    for c in read(OUT / "manifest.json"):
        frames = {}
        for k in ("ok", "good", "bad"):
            path = ROOT / "reports/localpair/data" / f"{c['id']}_{k}.png"
            require(sha(path) == c[k]["sha256"], "input")
            frames[k] = rgb(path)
        keys = {k: detector.extract(frame) for k, frame in frames.items()}
        feats = detector.features(keys["ok"], keys["good"])
        record = dict(
            feats=feats,
            reference=two(models, frames["ok"], frames["good"])["pred"]["fusion"],
            single=keys["good"][-1],
        )
        result["cases"].append(
            dict(
                id=c["id"],
                raw=record,
                reverse=predictions(**record),
                edge={k: upper(v) for k, v in keys.items()},
            )
        )
    result["end"] = now()
    dump(OUT / "controls.json", result)


if __name__ == "__main__":
    run()
