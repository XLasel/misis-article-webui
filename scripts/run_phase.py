"""Replay Shift120 from its original archive or extracted challenge directory."""
import argparse
import json
import platform
import sys
from contextlib import contextmanager
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from types import FunctionType
from zipfile import ZipFile

import cv2
import numpy as np
from skimage.color import rgb2gray
from skimage.registration import phase_cross_correlation

if __package__:
    from . import score_phase as score, shift_baseline as base
else:
    import score_phase as score
    import shift_baseline as base

require = score.require


@contextmanager
def data_reader(path):
    """Read fixed relative paths without extracting members into the checkout."""
    if path.is_dir():
        folder = path / "challenge" if (path / "challenge").is_dir() else path
        yield lambda name: (folder / name).read_bytes()
    else:
        require(score.sha(path.read_bytes()) == score.INPUTS["shift120-v1.zip"],
                "Unexpected archive SHA-256. Supply the original shift120-v1.zip.")
        with ZipFile(path) as archive:
            yield lambda name: archive.read("challenge/" + name)


def phase(before, after, unwrap):
    # Register the old pixels to the new crop. skimage returns (row, column).
    dy, dx = phase_cross_correlation(rgb2gray(after), rgb2gray(before),
                                     upsample_factor=1, normalization="phase",
                                     disambiguate=unwrap)[0]
    return (int(dx), int(dy)) if dx or dy else None


def bind(function, **overrides):
    """Reuse the frozen algorithm with isolated settings, leaving its globals intact."""
    return FunctionType(function.__code__, {**function.__globals__, **overrides})


def confirmed(before, after):
    candidate = phase(before, after, True)
    if candidate is not None and candidate == base._translation(before, after):
        return candidate
    return None


# Only the shift estimator and its abstention policy change. Keep the original
# connected-pixel filter, crop and box construction in shift_baseline.detect.
METHODS = {
    "contours": base.detect,
    "phase": bind(base.detect, _translation=lambda a, b: phase(a, b, False)),
    "phase_disambiguate": bind(base.detect, _translation=lambda a, b: phase(a, b, True)),
    "contours_no_thresholds": bind(
        base.detect, _translation=bind(base._translation, MIN_CORRELATION=-np.inf, MIN_MARGIN=-np.inf)
    ),
    "phase_disambiguate_verified": bind(base.detect, _translation=confirmed),
}


def predict(before, after):
    result = {}
    for name, method in METHODS.items():
        boxes = method(before, after)
        result[name] = [int(x) for x in boxes[0]] if boxes else None
    return result


def infer(path):
    with data_reader(path) as read:
        for name in ("manifest.json", "generation.json"):
            require(score.sha(read(name)) == score.INPUTS[name], f"Unexpected {name} SHA-256")
        manifest = json.loads(read("manifest.json"))
        require([r["id"] for r in manifest] == score.IDS, "Incomplete benchmark")
        cases = []
        for row in manifest:
            frames = {}
            for view in ("before", "after", "benign"):
                name = row["id"] + "_" + view + ".jpg"
                raw = read(name)
                require(score.sha(raw) == row["sha256"][view], f"Invalid JPEG hash for {name}")
                bgr = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
                require(bgr is not None and bgr.shape[:2] == (row["height"], row["width"]),
                        f"Unexpected dimensions for {name}")
                frames[view] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            predictions = {v: predict(frames["before"], frames[v]) for v in ("after", "benign")}
            case = {k: row[k] for k in ("id", "role", "width", "height", "bbox", "visible_bbox")}
            for method in score.VARIANTS:
                case[method] = {view: preds[method] for view, preds in predictions.items()}
            cases.append(case)
    return cases


def environment():
    require(sys.version_info[:2] == (3, 12), "Use Python 3.12 for the image replay")
    versions = {}
    for name, expected in score.pins().items():
        versions[name] = version(name)
        require(versions[name] == expected, f"Install {name}=={expected} before replay")
    return dict(python=platform.python_version(), platform=platform.platform(),
                hardware=platform.machine(), device="CPU", packages=versions)


def save(folder, env, cases, summary):
    folder.mkdir(parents=True, exist_ok=False)
    lines = [json.dumps(row, separators=(",", ":")) for row in cases]
    (folder / "cases.json").write_text("[\n" + ",\n".join(lines) + "\n]\n", encoding="utf-8")
    (folder / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    run = dict(
        experiment="Shift120 vector estimation and abstention, exploratory replay",
        recorded_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        baseline_commit="a0697f02139418e11fb7b097d38d3b684817d4b0",
        input_sha256=score.INPUTS, environment=env, checkpoint=None, random_seed=None,
        iou=score.IOU, delta=base.DELTA, min_support=base.MIN_SUPPORT,
        min_correlation=base.MIN_CORRELATION, min_margin=base.MIN_MARGIN,
        phase=dict(upsample_factor=1, normalization="phase", grayscale="skimage.color.rgb2gray"),
        initial=score.VARIANTS[:3], follow_up=score.VARIANTS[3:],
        source_sha256_lf={f: score.text_sha(score.ROOT / f) for f in score.SOURCES},
        output_sha256_lf={f: score.text_sha(folder / f) for f in ("cases.json", "summary.json")},
    )
    (folder / "run.json").write_text(json.dumps(run, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="shift120-v1.zip or extracted data")
    parser.add_argument("--output", type=Path, help="write a fresh run instead of checking saved boxes")
    args = parser.parse_args()
    env = environment()
    probe = np.zeros((90, 125, 3), dtype=np.float32)
    probe[20:35, 25:41] = 220
    for unwrap in (False, True):
        require(phase(probe, np.roll(probe, (14, -12), axis=(0, 1)), unwrap) == (-12, 14),
                "Incorrect phase sign or coordinate order")
    cases = infer(args.data)
    summary = score.summarize(cases)
    if args.output:
        save(args.output, env, cases, summary)
    else:
        expected = score.read(score.OUT / "cases.json")
        for case, ref in zip(cases, expected, strict=True):
            require(case == ref, f"Mismatch with archived boxes or labels at {case['id']}")
        require(summary == score.verify(), "Mismatch with archived scores")
    print("Verified 360 JPEGs and evaluated 120 scenarios with five methods.")
    print(json.dumps(summary["all"], indent=2))


if __name__ == "__main__":
    main()
