"""Verify the three common tables in both drafts without images or model weights."""

import csv
import hashlib
import re
import unittest
from collections import Counter, defaultdict
from itertools import groupby
from statistics import mean, stdev

from scripts.overlap_score import duplicate, key
from scripts.ru_score import ROOT, iou, read, sha

RESULTS = ROOT / "results"
CLASSES = {
    "broken_image": "Сбой загрузки изображения",
    "low_contrast": "Низкий контраст",
    "missing_content": "Пропажа элемента",
    "text_overflow": "Переполнение текстом",
    "clipped_content": "Обрезка содержимого",
    "distorted_image": "Искажение изображения",
    "overlap": "Перекрытие элементов",
    "style_inconsistency": "Нарушение стиля",
    "misalignment": "Нарушение выравнивания",
}
METHODS = {
    "yolo": "YOLO26s, один кадр",
    "upper": "Верхняя строка у края, один кадр",
    "match": "Сопоставление строк, два кадра",
    "ordered_light": "Гибрид без YOLO26s, два кадра",
    "ordered": "Гибрид с YOLO26s, два кадра",
}


def tables(path):
    """Keep row multiplicities, but allow independent header wording and row order."""
    lines = path.read_text(encoding="utf-8").splitlines()
    for in_table, group in groupby(lines, lambda line: line.startswith("|")):
        if not in_table:
            continue
        rows = list(group)
        if any(s.count("|") != rows[0].count("|") for s in rows[1:]):
            raise ValueError(f"{path}: inconsistent columns for {rows[0]}")
        if len(rows) > 2 and re.fullmatch(r"[|: -]+", rows[1]):
            yield Counter(
                tuple(cell.strip() for cell in line.strip("|").split("|"))
                for line in rows[2:]
            )


def counts(rows, targets, method, with_control):
    totals = Counter()
    for row in rows:
        views = row["views"]
        boxes = views["first"][method]
        # Both sets of coordinates are xywh. The first suggestion is class-agnostic.
        truth = targets[row["id"]]
        hits = [iou(box, truth) >= 0.50 for box in boxes[:3]]
        first = bool(hits) and hits[0]
        totals.update(signal=bool(boxes), hit=first, top3=any(hits))
        if with_control:
            warning = bool(views["reverse"][method])
            totals.update(reverse=warning, aligned=first and not warning)
    return totals


class SharedEvaluationTables(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.selected = read(RESULTS / "final/selection.json")["selected"]
        paths = ["paper/draft_ru.md", "paper/journal/draft_ru.md"]
        cls.drafts = {path: list(tables(ROOT / path)) for path in paths}

    def test_public_history_files(self):
        with (ROOT / "docs/history.csv").open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 9)
        self.assertEqual(len({r["path"] for r in rows}), len(rows))
        for row in rows:
            with self.subTest(path=row["path"]):
                self.assertRegex(row["commit_sha"], r"^[0-9a-f]{40}$")
                self.assertEqual(sha(ROOT / row["path"]), row["sha256"])

    def test_dataset_history(self):
        manifest = ROOT / "data/manifests/webui-v2.2.files.csv"
        snapshot = ROOT / "data/manifests/webui-v2.2.snapshot.json"
        version = read(snapshot)
        self.assertEqual(version["manifest_sha256"], sha(manifest))
        self.assertEqual((version["images"], version["boxes"]), (2242, 1690))
        for path, field, day in (
            ("yolo26s_v2.2_960_s0/run.json", "started_utc", "2026-11-08"),
            ("yolo26s_v2.2_960_s0/eval_val.json", "evaluated_utc", "2026-11-10"),
            ("r2/yolo26s_v2.2_960_s1/eval_val_t4.json", "evaluated_utc", "2026-12-01"),
            ("final/eval_test_t4.json", "evaluated_utc", "2026-12-11"),
        ):
            with self.subTest(path=path):
                record = read(RESULTS / path)
                self.assertEqual(record[field].split("T")[0], day)
                data = record["dataset"]
                self.assertEqual(data["version"], version["dataset_id"])
                self.assertEqual(data["manifest_sha256"], sha(manifest))
                self.assertEqual(data["snapshot_sha256"], sha(snapshot))

    def assert_table(self, rows, study_labels=None):
        for path, actual in self.drafts.items():
            labels = study_labels if study_labels and path == "paper/draft_ru.md" else {}
            expected = Counter((labels.get(row[0], str(row[0])), *map(str, row[1:])) for row in rows)
            with self.subTest(path=path, first=rows[0][0]):
                matches = actual.count(expected)
                if matches == 0:
                    closest = max(
                        actual, key=lambda t: (t & expected).total(), default=Counter()
                    )
                    self.fail(
                        f"Expected rows missing: {list((expected - closest).elements())}. "
                        f"Unexpected rows: {list((closest - expected).elements())}"
                    )
                self.assertEqual(matches, 1, "Duplicate table")

    def test_webui_test_split(self):
        report = RESULTS / "final/eval_test_t4.json"
        receipt = read(RESULTS / "final/receipt.json")
        # Normalise checkout line endings before checking the original Unix report.
        data = report.read_text(encoding="utf-8").encode("utf-8")
        self.assertEqual(hashlib.sha256(data).hexdigest(), receipt["test_sha256"])
        self.assertEqual(receipt["checkpoint_sha256"], self.selected["weights_sha256"])
        result = read(report)
        self.assertEqual(result["weights"], self.selected["weights"])
        self.assertEqual(result["split"], "test")
        self.assertTrue(result["final"])
        self.assertEqual(result["dataset"]["version"], "webui-v2.2")
        image = result["image_level"]
        self.assertEqual(image["selected_conf"], self.selected["image_level_conf"])
        self.assertEqual((image["n_normal"], image["n_anomalous"]), (147, 147))
        metrics = result["box"]["per_class"]
        self.assertEqual(metrics.keys(), CLASSES.keys())
        self.assertEqual(sum(m["gt_boxes"] for m in metrics.values()), 261)
        self.assertAlmostEqual(
            mean(m["AP50-95"] for m in metrics.values()), result["box"]["mAP50-95"], 4
        )
        rows = []
        for cls, label in CLASSES.items():
            score = metrics[cls]
            ap = f"{score['AP50-95']:.4f}".replace(".", ",")
            rows.append((label, score["gt_boxes"], ap))
        self.assert_table(rows)

    def test_validation_training_pairs(self):
        scores = {}
        for item in read(RESULTS / "final/selection.json")["candidates"]:
            file = ROOT / item["validation_report"]
            data = file.read_text(encoding="utf-8").encode("utf-8")
            self.assertEqual(hashlib.sha256(data).hexdigest(), item["validation_sha256"])
            scores[item["training_dataset"], item["seed"]] = read(file)["box"]["mAP50-95"]
        rows = []
        for i in range(3):
            x, y = scores["webui-v2.1", i], scores["webui-v2.2", i]
            rows.append((x, y, y - x))
        values = rows + [tuple(f(z) for z in zip(*rows)) for f in (mean, stdev)]
        expected = Counter()
        for name, (x, y, diff) in zip(("0", "1", "2", "Среднее", "Стандартное отклонение"), values):
            change = f"{diff:.4f}" if name.startswith("Станд") else f"{diff:+.4f}"
            expected[(name, *(n.replace(".", ",") for n in (f"{x:.4f}", f"{y:.4f}", change)))] += 1
        self.assertIn(expected, self.drafts["paper/draft_ru.md"])

    def test_shift_control_joint_outcome(self):
        observations = defaultdict(dict)
        with (RESULTS / "paired/challenge.csv").open(encoding="utf-8", newline="") as stream:
            for record in csv.DictReader(stream):
                group = observations[record["model"]]
                self.assertNotIn(record["id"], group)
                hit = float(record["target"]) >= .03
                alarm = float(record["benign"]) >= .03
                group[record["id"]] = (hit, alarm, hit and not alarm)
        study, journal = [], []
        for key, title, description in (
            ("single", "Один кадр", "YOLO26n, один кадр"),
            ("pair", "Пара", "YOLO26n, два кадра"),
            ("delta", "Пара с картой разности", "YOLO26n, два кадра и карта разности"),
            ("raw_diff", "Рамка изменений", "Рамка изменений"),
            ("movement", "Корреляция контуров", "Корреляция контуров"),
        ):
            runs = []
            for seed in (["—"] if key in ("raw_diff", "movement") else ["0", "1", "2"]):
                group = observations[key if seed == "—" else f"{key}_s{seed}"]
                self.assertEqual(len(group), 120)
                self.assertEqual(group.keys(), observations["single_s0"].keys())
                counts = [str(sum(column)) for column in zip(*group.values())]
                study.append((title, seed, *counts))
                runs.append(counts)
            journal.append((description, *(" / ".join(col) for col in zip(*runs))))
        self.assertIn(Counter(study), self.drafts["paper/draft_ru.md"])
        self.assertIn(Counter(journal), self.drafts["paper/journal/draft_ru.md"])

    def test_external_sites_and_paired_controls(self):
        hosts, kinds = set(), Counter()
        series, totals = [], Counter()
        controls = {method: [label] for method, label in METHODS.items()}
        paired = {"box-rank": ("clip", 16), "text-overlap": ("overlap", 9)}
        for name, series_label in (("local-pair", "Первая серия"), ("local-confirm", "Вторая серия"),
                                   ("box-rank", "Обрезки"), ("text-overlap", "Наложения")):
            folder = RESULTS / name
            run = read(folder / "run.json")
            self.assertFalse(run["development"])
            self.assertEqual(run["yolo"], self.selected["weights_sha256"])
            self.assertEqual(run["settings"]["single_cut"], self.selected["image_level_conf"])
            self.assertEqual(run["settings"]["single_cut"], 0.03)
            for part in ("manifest", "rows"):
                self.assertEqual(sha(folder / f"{part}.json"), run[part])
            cases = read(folder / "manifest.json")
            rows = read(folder / "rows.json")
            recorded = read(folder / "summary.json")["counts"]
            targets = {c["id"]: c["box"] for c in cases}
            self.assertEqual(len(targets), len(cases))
            self.assertCountEqual(targets.keys(), [r["id"] for r in rows])
            controlled = name in paired
            if controlled:
                kind, n = paired[name]
                self.assertEqual(Counter(c["kind"] for c in cases), {kind: n})
            for case in cases:
                host = key(case["url"])
                self.assertFalse(duplicate(host, hosts), host)
                hosts.add(host)
                kinds[case["kind"]] += 1
                if controlled:
                    a, b, c = (case[k]["width"] for k in ("ok", "good", "bad"))
                    self.assertGreater(a, b)
                    self.assertEqual(a - b, b - c)
            for method in METHODS if controlled else ("yolo",):
                stats = counts(rows, targets, method, controlled)
                for field, value in stats.items():
                    self.assertEqual(value, recorded[method][field], (name, method, field))
                if method == "yolo":
                    totals.update(stats)
                    series.append((series_label, len(rows), stats["signal"], stats["hit"], stats["top3"]))
                if controlled:
                    controls[method].extend(stats[k] for k in ("hit", "reverse", "aligned"))
        self.assertEqual(kinds, {"clip": 32, "overlap": 16})
        series.append(("Всего", len(hosts), totals["signal"], totals["hit"], totals["top3"]))
        self.assert_table(series, study_labels={"Обрезки": "Обрывы"})
        self.assert_table(list(controls.values()), study_labels={
            "YOLO26s, один кадр": "Детектор YOLO26s, один кадр",
            "Гибрид без YOLO26s, два кадра": "Гибрид без детектора YOLO26s, два кадра",
            "Гибрид с YOLO26s, два кадра": "Гибрид с детектором YOLO26s, два кадра",
        })
