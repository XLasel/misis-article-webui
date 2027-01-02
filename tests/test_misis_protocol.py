"""Check the captioned Shift120 example, two target rules and the paired site counts."""
import csv
import json
import unittest
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

from scripts.ru_score import iou
from scripts import shift_metrics, shift_prices
from scripts.score_phase import outcome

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

    def test_alignment_groups_and_reverse_order(self):
        rows = [r for r in self.rows if r["model"] == "movement"]
        self.assertCountEqual([row["id"] for row in rows], self.scenes.keys())
        groups = Counter()
        for row in rows:
            scene = self.scenes[row["id"]]
            hit = float(row["target"]) >= .03
            self.assertEqual(hit, float(row["reverse_hit"]) >= .03)
            groups[scene["cue"], hit] += 1
        for cue in ("low", "high"):
            total = groups[cue, True] + groups[cue, False]
            self.assertEqual((total, groups[cue, True]), (60, 44))
            rate = 100 * groups[cue, True] / total
            self.assertIn(f"{rate:.1f} % сдвигов".replace(".", ","), self.paper)

    def test_shift_example(self):
        scene = self.scenes["s020"]
        self.assertEqual((scene["role"], scene["axis"], scene["sign"], scene["px"],
                          scene["benign"]["role"]), ("btn", "y", 1, 30, "title"))
        row, = [r for r in self.rows if r["id"] == "s020" and r["model"] == "pair_s2"]
        self.assertGreaterEqual(float(row["target"]), 0.03)
        self.assertGreaterEqual(float(row["benign"]), 0.03)
        self.assertIn("webui-shift.png", self.tex)

    def test_shift_example_with_control(self):
        case, = [r for r in read("shift-phase/cases.json") if r["id"] == "s020"]
        for method, control in (("phase_disambiguate", 1), ("contours", 0)):
            with self.subTest(method=method):
                scores = outcome(case, method)
                self.assertEqual((scores["H"], scores["C"], scores["J"]),
                                 (1, control, 1 - control))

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

    def test_phase_table_and_comparisons(self):
        data = shift_metrics.verify()
        labels = {
            "phase": "Фазовая корреляция",
            "phase_disambiguate": "Фазовая корреляция с уточнением",
            "contours_no_thresholds": "Контуры без проверки пика",
            "margin_only": "Только отрыв",
            "peak_only": "Только высота",
            "contours": "Высота и отрыв",
            "phase_disambiguate_verified": "Фазовая корреляция с уточнением и проверкой по контурам",
        }
        section, = [s for s in self.paper.split("\n\n") if s.startswith("| Метод или проверка |")]
        expected = []
        for method, name in labels.items():
            r = data[method]
            row = [name, *(str(r[key]) for key in ("tp", "fp_shift", "fp_control", "fn")),
                   *(f"{r[key]*100:.2f}".replace(".", ",") for key in ("precision", "recall")),
                   str(r["joint"])]
            expected.append("| " + " | ".join(row) + " |")
            self.assertIn(" & ".join(row), self.tex)
        self.assertEqual(section.splitlines()[2:], expected)
        baseline, contours = data["phase_disambiguate"], data["contours"]
        loss = 100 * (baseline["tp"] - contours["tp"]) / baseline["tp"]
        gain = 100 * (contours["joint"] - baseline["joint"]) / len(self.scenes)
        self.assertIn(f"{loss:.1f} % меньше".replace(".", ","), self.paper)
        self.assertIn(f"{gain:.2f} процентного пункта".replace(".", ","), self.paper)
        abstract = self.paper.split("## Аннотация")[1].split("**Ключевые слова")[0]
        self.assertNotIn("107", abstract)
        for key in ("contours", "contours_no_thresholds"):
            for metric in ("precision", "recall"):
                self.assertIn(f"{100*data[key][metric]:.2f} %".replace(".", ","), abstract)
        self.assertIn("webui-method.png", self.tex)

    def test_joint_edits_on_page_copies(self):
        rows = read("shift-prices/cases.json")
        data = shift_prices.summarize(rows)
        self.assertEqual(data, read("shift-prices/run.json")["summary"])
        labels = {"no_thresholds": "Без проверки", "margin_only": "Только отрыв",
                  "peak_only": "Только высота", "contours": "Высота и отрыв"}
        for key, label in labels.items():
            row = data[key]
            cells = [label, *(str(row[box][edit]) for edit in ("shift", "both")
                              for box in ("block", "line")), str(row["edit_signals"])]
            self.assertIn("| " + " | ".join(cells) + " |", self.paper)
            self.assertIn(" & ".join(cells), self.tex)
        for kind in ("shift", "both"):
            rate = 100 * data["contours"]["block"][kind] / len(rows)
            self.assertIn(f"{rate:.2f} %".replace(".", ","), self.paper)
        for n in ("1", "3"):
            hits = data["contours"]["by_digits"][n]["both"]
            self.assertIn(f"{hits} из {len(rows)//2}", self.paper)
        with self.assertRaisesRegex(ValueError, "Incomplete trial"):
            shift_prices.summarize(rows[:-1] + [rows[0]])

    def test_secondary_threshold(self):
        totals = Counter()
        for row in self.rows:
            mode = row["model"].split("_")[0]
            if mode in {"single", "pair"}:
                totals[mode] += float(row["target"]) >= .15 and float(row["benign"]) < .15
                totals[mode + "_alerts"] += float(row["benign"]) >= .15
        self.assertEqual([totals[k] / 3 for k in ("pair", "single", "pair_alerts")], [14, 4, 97])
        self.assertIn("при пороге 0,15", self.paper)

    def test_line_net_validation(self):
        run = read("line-net/run.json")
        self.assertEqual((run["parameters"], run["settings"]["val"]), (61026, 2048))
        best = max(run["history"], key=lambda row: row["validation"]["mean_f1"])
        self.assertEqual(run["selected"], best["epoch"])
        report = best["validation"]
        scores = []
        for kind in ("clip", "overlap"):
            counts = report[kind]
            value = 2 * counts["correct"] / (counts["alerts"] + counts["positive"])
            self.assertAlmostEqual(value, counts["f1"])
            scores.append(value)
        self.assertAlmostEqual(sum(scores) / 2, report["mean_f1"])
        for value in [*scores, report["mean_f1"]]:
            self.assertIn(f"{value:.3f}".replace(".", ","), self.paper)

    def test_hybrid_diagram(self):
        svg = ET.parse(ROOT / "paper/figures/webui-hybrid.svg")
        self.assertIn("webui-hybrid.png", self.tex)
        labels = list(svg.getroot().itertext())
        for series, case, alert in (("box-rank", "rb_structure", True),
                                    ("text-overlap", "oa_kitchen", False)):
            target, = [r for r in read(f"{series}/manifest.json") if r["id"] == case]
            row, = [r for r in read(f"{series}/rows.json") if r["id"] == case]
            views = row["views"]
            box = views["first"]["ordered_light"][0]
            for name, coords in (("target", target["box"]), ("first", box)):
                rect = svg.find(f".//*[@id='{case}-{name}']")
                self.assertIsNotNone(rect)
                self.assertEqual([int(rect.get(k)) for k in ("x", "y", "width", "height")], coords)
            overlap = iou(box, target["box"])
            self.assertIn(f"Перекрытие {overlap:.3f}".replace(".", ","), labels)
            # reverse runs from the widest readable view to the middle one.
            self.assertEqual(bool(views["reverse"]["ordered_light"]), alert)
            if case == "oa_kitchen":
                self.assertEqual(views["first"]["match"][1], box)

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
