"""Run all variants in a common pass with frozen checkpoints and two controls."""

import argparse
from importlib.metadata import version
import json
import subprocess
from time import perf_counter
import cv2
import numpy as np
import torch

from local_pair_score import (
    ROOT,
    OUT,
    read,
    sha,
    require,
    PINNED,
    PAIRS,
    check,
    predictions,
    summary,
    CUTOFF,
)
from local_pair import LocalPair, DB_SHA
from natural_trial import model, two, code_identity, environment, now, rgb, dump
from line_net import WEIGHTS


def evaluate(dev):
    code = code_identity()
    require(code["commit"] and not code["dirty"], "Freeze run, model, and manifest first")
    prefix = "dev_" if dev else ""
    dest = lambda k: OUT / f"{prefix}{k}.json"
    data = ROOT / "reports/localpair" / ("dev" if dev else "data")
    cases = read(dest("manifest"))
    check(cases, dev)
    keys = lambda c: [k for k in ["bad", "good", "bad2", "good2", "ok"] if c.get(k)]
    for c in cases:
        for k in keys(c):
            require(sha(data / f"{c['id']}_{k}.png") == c[k]["sha256"], "Changed input")
    torch.use_deterministic_algorithms(True)
    detector = LocalPair()
    models = [model(j, read(ROOT / "results/price288/freeze.json")) for j in range(3)]
    run = dict(
        code=code,
        development=dev,
        started=now(),
        environment=environment(),
        pinned={f: sha(ROOT / f) for f in PINNED},
        manifest=sha(dest("manifest")),
        cutoff=CUTOFF,
        ocr=DB_SHA,
        cnn=sha(WEIGHTS),
        yolo=read(ROOT / "results/final/selection.json")["selected"]["weights_sha256"],
        legacy=[m[2] for m in models],
        settings=dict(
            cpu=True,
            threads=3,
            opencv_threads=1,
            precision="float32",
            legacy_align="common top left, zero-pad to 32",
            single_size=960,
            single_cut=0.03,
            nms=0.45,
            top=3,
        ),
    )
    run["environment"].update(
        cpu=subprocess.getoutput("sysctl -n machdep.cpu.brand_string"),
        numpy=np.__version__,
        opencv=cv2.__version__,
        onnxruntime=version("onnxruntime"),
        rapidocr=version("rapidocr-onnxruntime"),
    )
    rows = []
    evidence = []
    for c in cases:
        begin = perf_counter()
        frames = {k: rgb(data / f"{c['id']}_{k}.png") for k in keys(c)}
        require(
            all(a.shape[:2] == (c[k]["height"], c[k]["width"]) for k, a in frames.items()),
            "wrong viewport",
        )
        features = {k: detector.extract(frame) for k, frame in frames.items()}
        views = {}
        raw = {}
        for label, (left, right) in PAIRS.items():
            if right not in frames:
                continue
            base = two(models, frames[left], frames[right])["pred"]["fusion"]
            feats = detector.features(features[left], features[right])
            raw[label] = dict(feats=feats, reference=base, single=features[right][-1])
            views[label] = predictions(**raw[label])
        rows.append(dict(id=c["id"], views=views))
        evidence.append(dict(id=c["id"], views=raw))
        print(len(rows), round(perf_counter() - begin, 2), flush=True)
    dest("evidence").write_text(json.dumps(evidence, allow_nan=False, separators=(",", ":")) + "\n")
    dump(dest("rows"), rows)
    dump(dest("summary"), summary(cases, rows))
    run.update(evidence=sha(dest("evidence")), rows=sha(dest("rows")), finished=now())
    dump(dest("run"), run)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["dev", "test"])
    evaluate(parser.parse_args().stage == "dev")
