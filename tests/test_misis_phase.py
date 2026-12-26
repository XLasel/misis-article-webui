"""Regression tests for the five-way Shift120 comparison, without image libraries."""
import unittest

from scripts import score_phase as phase


class PhaseStudy(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = phase.read(phase.OUT / "cases.json")
        cls.summary = phase.verify()

    def test_exact_half_and_unrelated_control_box(self):
        case = {
            "id": "test", "width": 200, "height": 100,
            "bbox": [10, 10, 20, 10], "visible_bbox": [20, 10, 10, 10],
            "phase": {"after": [10, 10, 20, 20], "benign": [99, 60, 100, 61]},
        }
        self.assertEqual(phase.outcome(case, "phase"), dict(H=1, C=1, J=0, V=0, VJ=0))
        case["phase"]["benign"] = None
        self.assertEqual(phase.outcome(case, "phase")["J"], 1)
        case["phase"]["after"] = None
        self.assertEqual(phase.outcome(case, "phase"), dict(H=0, C=0, J=0, V=0, VJ=0))

    def test_invalid_predictions_and_duplicate_scenarios(self):
        case = {**self.cases[0], "phase": {"after": [4, 4, 4, 12], "benign": None}}
        with self.assertRaisesRegex(ValueError, "invalid phase prediction"):
            phase.outcome(case, "phase")
        with self.assertRaisesRegex(ValueError, "s001 through s120"):
            phase.summarize([self.cases[1], *self.cases[1:]])

    def test_fixed_comparison(self):
        expected = {
            "contours": (88, 0, 88, 100, 100),
            "phase": (86, 99, 14, 94, 15),
            "phase_disambiguate": (92, 99, 15, 104, 21),
            "contours_no_thresholds": (92, 107, 8, 104, 12),
            "phase_disambiguate_verified": (88, 0, 88, 100, 100),
        }
        self.assertEqual(self.summary["all"]["n"], 120)
        for method, counts in expected.items():
            row = self.summary["all"][method]
            self.assertEqual(tuple(row[k] for k in ("H", "C", "J", "V", "VJ")), counts)
        for case in self.cases:
            self.assertEqual(case["contours"], case["phase_disambiguate_verified"])

    def test_paired_contrast(self):
        self.assertEqual(self.summary["phase_disambiguate_H"], {"11": 88, "01": 4, "00": 28})
        self.assertEqual(self.summary["phase_disambiguate_J"], {"11": 15, "10": 73, "00": 32})
        for method in phase.VARIANTS[1:]:
            for key in ("H", "C", "J"):
                pair = self.summary[f"{method}_{key}"]
                self.assertEqual(sum(pair.values()), 120)
                self.assertEqual(pair.get("11", 0) + pair.get("01", 0),
                                 self.summary["all"][method][key])
