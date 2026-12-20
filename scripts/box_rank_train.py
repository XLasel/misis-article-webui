"""Fit regularized site-stratified choice models. Each held-out site includes both views."""

import argparse, json, os, platform, subprocess
from datetime import datetime, timezone

os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np
from box_rank import (
    DEST,
    ROOT,
    OUT,
    CONF,
    MODES,
    encode,
    require,
    iou,
    sha,
    data,
    responses,
    read,
)

REG = (0.002, 0.01, 0.05, 0.25)
FILES = [
    "scripts/box_rank.py",
    "scripts/box_rank_dev.py",
    "scripts/box_rank_train.py",
    "scripts/local_pair_rank.py",
    "scripts/ru_score.py",
    "experiments/box-rank/README.md",
    "results/box-rank/development.json",
    *[
        "results/local-pair/" + k + ".json"
        for k in ["controls", "dev_manifest", "dev_evidence", "manifest", "evidence"]
    ],
    "results/local-confirm/manifest.json",
    "results/local-confirm/evidence.json",
]


def prepare(sites, mode):
    blocks = []
    keys = []
    counts = dict(sites=0, proposals=0, matches=0, alternatives=0, controls=0)
    for i, c in enumerate(sites):

        def vectors(view):
            feats, size = c[view]
            return [encode(f, feats, size, mode) for f in feats]

        fv = vectors("positive")
        ctrl = vectors("negative")
        overlap = [iou(f["box"], c["target"]) for f in c["positive"][0]]
        possible = [row for row, a in zip(fv, overlap) if a >= 0.5]
        rival = [row for row, a in zip(fv, overlap) if a < 0.30]
        counts["proposals"] += len(fv)
        if not possible:
            continue
        counts["sites"] += 1
        counts["matches"] += len(possible)
        counts["alternatives"] += len(rival)
        counts["controls"] += len(ctrl)
        keys = list(possible[0])
        for row in possible:
            target = np.array(list(row.values()))
            alternatives = np.array([list(r.values()) for r in rival + ctrl])
            blocks.append((i, 1 / len(possible), alternatives - target))
    n = sum(len(d) + 1 for _, _, d in blocks)
    X = np.zeros((n, len(keys)))
    offsets = []
    bag = []
    weights = []
    group = []
    for i, w, d in blocks:
        start = len(bag)
        offsets.append(start)
        weights.append(w)
        group.append(i)
        X[start + 1 : start + 1 + len(d)] = d
        bag.extend([len(group) - 1] * (1 + len(d)))
    return (
        (X, np.array(offsets), np.array(bag), np.array(weights), np.array(group)),
        keys,
        counts,
    )


def fit(inputs, keys, reg, hold):
    X, idx, bag, weights, group = inputs
    w = weights * (group != hold)
    w /= w.sum()
    theta = np.zeros(X.shape[1])
    eye = np.eye(len(theta))

    def eval_loss(t, derivative=False):
        z = X @ t
        peak = np.maximum.reduceat(z, idx)
        ex = np.exp(z - peak[bag])
        norm = np.add.reduceat(ex, idx)
        obj = float(w @ (np.log(norm) + peak) + reg * 0.5 * (t @ t))
        if not derivative:
            return obj
        p = ex / norm[bag]
        avg = np.add.reduceat(X * p[:, None], idx, axis=0)
        g = w @ avg + reg * t
        residual = X - avg[bag]
        H = residual.T @ (residual * (p * w[bag])[:, None]) + reg * eye
        return obj, g, H

    for _ in range(50):
        value, g, H = eval_loss(theta, True)
        if np.max(abs(g)) < 1e-8:
            break
        direction = np.linalg.solve(H, g)
        step = 1.0
        while step > 1e-9 and eval_loss(
            theta - step * direction
        ) > value - 1e-4 * step * (direction @ g):
            step *= 0.5
        theta -= step * direction
    require(np.max(abs(eval_loss(theta, True)[1])) < 1e-6, "convergence")
    return {k: round(float(v), 10) for k, v in zip(keys, theta, strict=True)}


def peaks(c, params, mode):
    def best(k):
        feats, size = c[k]
        values = responses(feats, size, params, mode)
        return max(zip(values, feats), key=lambda p: p[0], default=(None, None))

    s, f = best("positive")
    return dict(
        id=c["id"],
        positive=s,
        correct=bool(f and iou(f["box"], c["target"]) >= 0.5),
        negative=best("negative")[0],
    )


def choose(rows):
    thresholds = sorted(
        set(v for r in rows for v in (r["positive"], r["negative"]) if v is not None)
    )
    options = []
    for cut in thresholds:
        hit = joint = control = signal = 0
        for r in rows:
            yes = r["positive"] is not None and r["positive"] >= cut
            alarm = r["negative"] is not None and r["negative"] >= cut
            ok = yes and r["correct"]
            signal += yes
            hit += ok
            control += alarm
            joint += ok and not alarm
        options.append(
            (
                (joint, hit, -control, -signal, cut),
                dict(
                    threshold=cut,
                    hit=hit,
                    aligned=joint,
                    control=control,
                    signal=signal,
                ),
            )
        )
    return max(options, key=lambda item: item[0])[1]


def train(sites):
    models = {}
    records = {}
    for mode in MODES:
        baseline = mode == "retuned"
        if not baseline:
            inputs, keys, counts = prepare(sites, mode)
        search = []
        for reg in [None] if baseline else REG:
            rows = [
                peaks(c, {} if baseline else fit(inputs, keys, reg, i), mode)
                for i, c in enumerate(sites)
            ]
            search.append(dict(reg=reg, rows=rows, **choose(rows)))
        opt = max(
            search,
            key=lambda r: (
                r["aligned"],
                r["hit"],
                -r["control"],
                -r["signal"],
                r["reg"] or 0,
            ),
        )
        params = {} if baseline else fit(inputs, keys, opt["reg"], -1)
        models[mode] = dict(reg=opt["reg"], threshold=opt["threshold"], params=params)
        records[mode] = dict(search=search, counts={} if baseline else counts)
    return models, records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    flag = parser.parse_args().check

    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()

    if not flag:
        require(not git("status", "--porcelain"), "commit the training inputs first")
    start = datetime.now(timezone.utc).isoformat()
    models, cv = train(data())
    for m, report in cv.items():
        print(
            m,
            report["counts"],
            [
                (
                    x["reg"],
                    x["hit"],
                    x["aligned"],
                    x["control"],
                    round(x["threshold"], 3),
                )
                for x in report["search"]
            ],
        )

    def save(name, x):
        p = DEST / f"{name}.json"
        if flag:
            require(x == read(p), name)
        else:
            p.write_text(
                json.dumps(x, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
            )
        return sha(p)

    model = save("model", models)
    folds = save("folds", cv)
    if not flag:
        save(
            "train",
            dict(
                code=dict(commit=git("rev-parse", "HEAD"), dirty=False),
                start=start,
                finish=datetime.now(timezone.utc).isoformat(),
                sources={k: sha(ROOT / k) for k in FILES},
                model=model,
                folds=folds,
                environment=dict(
                    python=platform.python_version(),
                    platform=platform.platform(),
                    cpu=subprocess.getoutput("sysctl -n machdep.cpu.brand_string"),
                    numpy=np.__version__,
                    threads=1,
                ),
                settings=dict(
                    seed=None,
                    initialization="zeros",
                    order="manifest",
                    optimizer="Newton with backtracking",
                    dtype="float64",
                    penalties=REG,
                    positive=0.5,
                    rival=0.30,
                    control="ok to good",
                    split="leave one site out",
                ),
            ),
        )


if __name__ == "__main__":
    main()
