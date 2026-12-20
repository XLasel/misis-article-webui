"""Check the captioned Shift120 example, two target rules and the paired site counts."""
import csv
import json
import unittest
from collections import Counter
from pathlib import Path

from scripts.ru_score import iou

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def read(name):
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


class TestEvaluationProtocol(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        design = "paired/benchmark/manifest.json" if (ROOT / "scripts/misis_dist.py").exists() else "paired/design.json"
        cls.scenes = {r["id"]: r for r in read(design)}
        with (RESULTS / "paired/challenge.csv").open(newline="", encoding="utf-8") as f:
            cls.rows = list(csv.DictReader(f))
        cls.paper = (ROOT / "paper/draft_ru.md").read_text(encoding="utf-8")
        cls.tex = (ROOT / "article.tex").read_text(encoding="utf-8")

    def test_shift_example(self):
        scene = self.scenes["s020"]
        self.assertEqual((scene["role"], scene["axis"], scene["sign"], scene["px"],
                          scene["benign"]["role"]), ("btn", "y", 1, 30, "title"))
        row, = [r for r in self.rows if r["id"] == "s020" and r["model"] == "pair_s2"]
        self.assertGreaterEqual(float(row["target"]), 0.03)
        self.assertGreaterEqual(float(row["benign"]), 0.03)
        self.assertIn("webui-shift.png", self.tex)

    def test_same_predictions_for_both_label_boxes(self):
        labels = {key for key, s in self.scenes.items() if s["role"] == "label"}
        self.assertEqual(len(labels), 24)
        scores = read("paired/eval_labels.json")
        self.assertTrue(scores["exploratory"])
        for title, methods in (("Сеть по двум кадрам", ["pair_s0", "pair_s1", "pair_s2"]),
                               ("Корреляция контуров", ["movement"])):
            cells = []
            for metric in ("hit", "success"):
                for box, field in (("full", "target"), ("text", "visible")):
                    counts = []
                    for method in methods:
                        data = [r for r in self.rows if r["model"] == method and r["id"] in labels]
                        self.assertCountEqual([r["id"] for r in data], labels)
                        n = sum(float(r[field]) >= 0.03 and
                                (metric == "hit" or float(r["benign"]) < 0.03) for r in data)
                        self.assertEqual(n, scores["runs"][method][metric][box])
                        counts.append(str(n))
                    cells.append(" / ".join(counts))
            self.assertIn("| " + " | ".join([title, *cells]) + " |", self.paper)

    def test_secondary_threshold(self):
        totals = Counter()
        for row in self.rows:
            mode = row["model"].split("_")[0]
            if mode in {"single", "pair"}:
                totals[mode] += float(row["target"]) >= .15 and float(row["benign"]) < .15
                totals[mode + "_alerts"] += float(row["benign"]) >= .15
        self.assertEqual([totals[k] / 3 for k in ("pair", "single", "pair_alerts")], [14, 4, 97])
        self.assertIn("при пороге 0,15", self.paper)

    def test_paired_site_outcomes(self):
        targets = {s["id"]: s["box"] for s in read("box-rank/manifest.json")}
        counts = [Counter(), Counter()]
        for row in read("box-rank/rows.json"):
            views = row["views"]
            hit, joint = [], []
            for method in ("ordered_light", "upper"):
                predictions = views["first"][method]
                found = bool(predictions) and iou(predictions[0], targets[row["id"]]) >= .5
                hit.append(found)
                joint.append(found and not views["reverse"][method])
            counts[0][tuple(hit)] += 1
            counts[1][tuple(joint)] += 1
        self.assertEqual([[c[k] for k in ((1, 1), (1, 0), (0, 1), (0, 0))] for c in counts],
                         [[6, 5, 2, 3], [1, 3, 5, 7]])
        for triplet in ("11 / 9 / 4", "8 / 4 / 6", "6 / 2 / 6"):
            self.assertIn(triplet, self.tex)
