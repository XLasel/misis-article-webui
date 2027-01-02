"""Offline localization checks. No image dependencies or external files."""
import unittest

from scripts import shift_metrics as shift


class ShiftMetricsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scores = shift.verify()
        cls.cases = shift.phase.read(shift.phase.OUT / "cases.json")
        cls.decisions = (shift.OUT / "decisions.csv").read_text(encoding="utf-8")

    def test_bad_box_and_abstention_are_different_errors(self):
        row = shift.metrics([(1, 1, 1), (0, 1, 0), (0, 0, 0)])
        self.assertEqual((row["fp_shift"], row["fp_control"], row["fn"]), (1, 1, 2))
        self.assertEqual(row["abstained_shift"], 1)
        self.assertEqual(row["joint"], 0)
        self.assertEqual(row["precision"], 1 / 3)
        self.assertEqual(row["recall"], 1 / 3)
        self.assertEqual(row["f1"], 1 / 3)
        self.assertIsNone(shift.metrics([(0, 0, 0)])["precision"])
        with self.assertRaises(ValueError):
            shift.metrics([(1, 0, 0)])

    def test_summary_from_counts(self):
        expected = {
            # TP, erroneous box on displaced image, control box, abstentions, joint.
            "raw_diff": (80, 40, 120, 0, 0),
            "phase": (86, 34, 99, 0, 14),
            "phase_disambiguate": (92, 28, 99, 0, 15),
            "phase_disambiguate_verified": (88, 28, 0, 4, 88),
            "contours_no_thresholds": (92, 28, 107, 0, 8),
            "margin_only": (92, 28, 21, 0, 77),
            "peak_only": (88, 28, 0, 4, 88),
            "contours": (88, 28, 0, 4, 88),
            "peak_060": (89, 28, 0, 3, 89),
            "peak_080": (87, 28, 0, 5, 87),
            "margin_025": (88, 28, 0, 4, 88),
            "margin_100": (87, 27, 0, 6, 87),
        }
        self.assertEqual(self.scores.keys(), expected.keys())
        for method, counts in expected.items():
            with self.subTest(method=method):
                row = self.scores[method]
                keys = ("tp", "fp_shift", "fp_control", "abstained_shift", "joint")
                self.assertEqual(tuple(row[k] for k in keys), counts)
                hits, wrong, control, _, _ = counts
                self.assertEqual(row["fp"], wrong + control)
                self.assertEqual(row["fn"], 120 - hits)
                p = hits / (hits + wrong + control)
                r = hits / 120
                self.assertEqual(row["precision"], p)
                self.assertEqual(row["recall"], r)
                self.assertAlmostEqual(row["f1"], 2 * p * r / (p + r))

    def test_same_predictions_for_both_checks_and_peak_alone(self):
        cases = list(shift.expand(self.cases, self.decisions))
        self.assertEqual(len(cases), 120)
        for c in cases:
            self.assertEqual(c["peak_only"], c["contours"], c["id"])

    def test_published_metric_tables(self):
        source = (shift.phase.ROOT / "docs/shift-metrics.md").read_text(encoding="utf-8")
        lines = [line.replace("**", "").strip("|").split(" | ")
                 for line in source.splitlines() if line.startswith("| ")]
        main = ("raw_diff", "phase", "phase_disambiguate", "phase_disambiguate_verified",
                "contours_no_thresholds", "margin_only", "peak_only", "contours")
        grid = ("peak_060", "contours", "peak_080", "margin_025", "margin_100")
        self.assertEqual(len(lines), 2 + len(main) + len(grid))

        def percent(value):
            return f"{100 * value:.2f}".replace(".", ",")

        for i, method in enumerate(main, 1):
            row = self.scores[method]
            counts = [str(row[k]) for k in ("tp", "fp_shift", "fp_control", "fp", "fn")]
            values = [percent(row[k]) for k in ("precision", "recall", "f1")]
            self.assertEqual([x.strip() for x in lines[i][1:]], counts + values, method)
        for i, method in enumerate(grid, 2 + len(main)):
            row = self.scores[method]
            keys = ("tp", "fp_shift", "abstained_shift", "fp_control")
            values = [str(row[k]) for k in keys] + [percent(row["f1"])]
            self.assertEqual([x.strip() for x in lines[i][2:]], values, method)

    def test_reject_incomplete_and_inconsistent_decisions(self):
        with self.assertRaisesRegex(ValueError, "Missing or reordered"):
            list(shift.expand(self.cases, self.decisions.rsplit("\n", 2)[0]))
        rows = self.decisions.splitlines()
        rows[1] = "s001,after,0,1,1,1,1,1"
        with self.assertRaisesRegex(ValueError, "Two single checks"):
            list(shift.expand(self.cases, "\n".join(rows)))


if __name__ == "__main__":
    unittest.main()
