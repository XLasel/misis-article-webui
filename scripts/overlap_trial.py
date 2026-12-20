"""Run all variants in a common pass with frozen checkpoints and two controls."""

import json
import subprocess
from importlib.metadata import version
from time import perf_counter

import cv2
import numpy as np
import torch
from box_rank_score import DEST as FIT
from box_rank_score import all_boxes, verify_train
from line_net import WEIGHTS
from local_confirm_score import PAIRS
from local_pair import DB_SHA, LocalPair
from local_pair_control import upper
from local_pair_score import CUTOFF, ROOT, read, require, sha
from natural_trial import code_identity, dump, environment, model, now, rgb, two
from overlap_score import DEST, LOCK, check, summary


def evaluate():
    code = code_identity()
    require(
        code["commit"] and not code["dirty"], "Freeze run, model, and manifest first"
    )

    def dest(k):
        return DEST / f"{k}.json"

    data = ROOT / "reports/localpair/overlap_data"
    cases = read(dest("manifest"))
    check(cases)
    require(
        not any(dest(k).exists() for k in ("rows", "evidence", "summary", "run")),
        "Use a clean reproduction directory to preserve the original outputs",
    )
    learned = verify_train()
    keys = ("bad", "good", "bad2", "good2", "ok")
    for c in cases:
        for k in keys:
            require(sha(data / f"{c['id']}_{k}.png") == c[k]["sha256"], "Changed input")
    torch.use_deterministic_algorithms(True)
    detector = LocalPair()
    models = [model(j, read(ROOT / "results/price288/freeze.json")) for j in range(3)]
    run = {
        "code": code,
        "development": False,
        "ranker": sha(FIT / "model.json"),
        "started": now(),
        "environment": environment(),
        "pinned": {f: sha(ROOT / f) for f in LOCK},
        "manifest": sha(dest("manifest")),
        "cutoff": CUTOFF,
        "ocr": DB_SHA,
        "cnn": sha(WEIGHTS),
        "yolo": read(ROOT / "results/final/selection.json")["selected"][
            "weights_sha256"
        ],
        "legacy": [m[2] for m in models],
        "settings": {
            "cpu": True,
            "threads": 3,
            "opencv_threads": 1,
            "precision": "float32",
            "legacy_align": "common top left, zero-pad to 32",
            "single_size": 960,
            "single_cut": 0.03,
            "nms": 0.45,
            "top": 3,
        },
    }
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
        frames = {k: rgb(data / f"{c['id']}_{k}.png") for k in keys}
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
            base = two(models, frames[left], frames[right])["pred"]["fusion"]
            feats = detector.features(features[left], features[right])
            raw[label] = {
                "feats": feats,
                "reference": base,
                "single": features[right][-1],
            }
            edge = upper(features[right])
            raw[label]["upper"] = edge
            views[label] = all_boxes(raw[label], frames[right].shape[1::-1], learned)
        rows.append({"id": c["id"], "views": views})
        evidence.append({"id": c["id"], "views": raw})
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
