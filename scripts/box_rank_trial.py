"""Run all variants in a common pass with frozen checkpoints and two controls."""

from importlib.metadata import version
import json
import subprocess
from time import perf_counter
import cv2
import numpy as np
import torch

from local_pair_score import ROOT, read, sha, require, CUTOFF
from local_confirm_score import PAIRS
from box_rank_score import DEST, LOCK, summary, check, all_boxes, verify_train
from local_pair_control import upper
from local_pair import LocalPair, DB_SHA
from natural_trial import model, two, code_identity, environment, now, rgb, dump
from line_net import WEIGHTS


def evaluate():
    code = code_identity()
    require(
        code["commit"] and not code["dirty"], "Freeze run, model, and manifest first"
    )
    dest = lambda k: DEST / f"{k}.json"
    data = ROOT / "reports/localpair/rank_data"
    cases = read(dest("manifest"))
    check(cases)
    learned = verify_train()
    keys = lambda c: [k for k in ["bad", "good", "bad2", "good2", "ok"] if c.get(k)]
    for c in cases:
        for k in keys(c):
            require(sha(data / f"{c['id']}_{k}.png") == c[k]["sha256"], "Changed input")
    torch.use_deterministic_algorithms(True)
    detector = LocalPair()
    models = [model(j, read(ROOT / "results/price288/freeze.json")) for j in range(3)]
    run = dict(
        code=code,
        development=False,
        ranker=sha(DEST / "model.json"),
        started=now(),
        environment=environment(),
        pinned={f: sha(ROOT / f) for f in LOCK},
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
            all(
                a.shape[:2] == (c[k]["height"], c[k]["width"])
                for k, a in frames.items()
            ),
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
            edge = upper(features[right])
            raw[label]["upper"] = edge
            views[label] = all_boxes(raw[label], frames[right].shape[1::-1], learned)
        rows.append(dict(id=c["id"], views=views))
        evidence.append(dict(id=c["id"], views=raw))
        print(len(rows), round(perf_counter() - begin, 2), flush=True)
    dest("evidence").write_text(
        json.dumps(evidence, allow_nan=False, separators=(",", ":")) + "\n"
    )
    dump(dest("rows"), rows)
    dump(dest("summary"), summary(cases, rows, evidence, learned))
    run.update(evidence=sha(dest("evidence")), rows=sha(dest("rows")), finished=now())
    dump(dest("run"), run)


if __name__ == "__main__":
    evaluate()
