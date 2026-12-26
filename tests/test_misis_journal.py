"""Check the shortened Russian journal source separately from the MISIS layout."""

import re
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from docx import Document

from scripts.ru_score import ROOT, read
from scripts.misis_journal import build


class TestJournal(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.text = (ROOT / "paper/journal/draft_ru.md").read_text(encoding="utf-8")

    def test_front_matter(self):
        title, names, institution, summary, terms = self.text.split("\n\n")[:5]
        self.assertNotRegex(title, r"[A-ZА-ЯЁ]{2,}")
        self.assertEqual(names, "**Екатерина Алексеевна Булгакова¹, Ксения Павловна Карпова¹**")
        self.assertEqual(institution, "¹ Национальный исследовательский технологический "
                         "университет «МИСИС», Москва, Российская Федерация")
        self.assertTrue(summary.startswith("**Аннотация.** В работе"))
        words = summary.removeprefix("**Аннотация.** ").split()
        self.assertTrue(150 <= len(words) <= 250)
        self.assertNotRegex(summary, r"[A-ZА-ЯЁ]{2,}")
        self.assertTrue(3 <= len(terms.split(",")) <= 6)
        self.assertNotRegex(self.text, r"(?m)^## \d")
        # A guard on draft length. Final page count requires typesetting.
        plain = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", self.text)
        plain = re.sub(r"(?m)^\|[-:| ]+\|$", "", plain)
        plain = " ".join(
            plain.replace("|", " ").replace("**", "").replace("#", "").split()
        )
        self.assertTrue(10000 <= len(plain) <= 20000)

    def test_editable_manuscript(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "article.docx"
            build(path)
            doc = Document(path)
        title, names, *_ = self.text.split("\n\n")
        self.assertEqual(doc.core_properties.title, title.removeprefix("# "))
        self.assertEqual(doc.core_properties.author, names.strip("*").replace("¹", ""))
        self.assertEqual(len(doc.tables), 5)
        for table in doc.tables:
            for row in table.rows[:-1]:
                self.assertTrue(all(c.paragraphs[0].paragraph_format.keep_with_next
                                    for c in row.cells))
            self.assertFalse(table.rows[-1].cells[0].paragraphs[0].paragraph_format.keep_with_next)
        self.assertEqual(len(doc.inline_shapes), 3)
        self.assertEqual(re.findall(r"^!\[Рис\. (\d+)\.", self.text, re.M), ["1", "2", "3"])
        targets = {rel.target_ref for rel in doc.part.rels.values() if rel.is_external}
        self.assertEqual(targets, set(re.findall(r"\]\((https://[^)]+)\)", self.text)))
        self.assertIn("J=H(1−C)", doc._element.xpath(".//m:t/text()"))
        self.assertEqual(len(doc._element.xpath(".//m:sSub")), 6)
        self.assertEqual(len(doc._element.xpath(".//m:rad")), 1)
        self.assertNotIn("$", "".join(doc._element.xpath(".//w:t/text()")))

    def test_ranking_differences(self):
        delta = read(ROOT / "results/val-ranked/eval_ranked.json")["delta"]
        differences = [delta[target]["map50_95"] for target in ("remainder", "whole")]
        self.assertLess(differences[0] * differences[1], 0)
        for value in differences:
            self.assertIn(f"{value:+.4f}".replace(".", ",").replace("-", "−"), self.text)

    def test_shift_methods(self):
        counts = read(ROOT / "results/shift-phase/summary.json")["all"]
        self.assertEqual(counts["n"], 120)
        methods = {
            "phase": "Фазовая корреляция",
            "phase_disambiguate": "Фазовая корреляция с разрешением неоднозначности",
            "contours": "Корреляция контуров с проверкой пика",
            "contours_no_thresholds": "Корреляция контуров без проверки пика",
            "phase_disambiguate_verified":
                "Фазовая корреляция с разрешением неоднозначности и подтверждением по контурам",
        }
        table, = [block for block in self.text.split("\n\n") if block.startswith("| Вариант |")]
        rows = []
        for method, name in methods.items():
            values = " | ".join(str(counts[method][key]) for key in ("H", "C", "J"))
            rows.append(f"| {name} | {values} |")
        self.assertEqual(table.splitlines()[2:], rows)
        delta = counts["contours"]["J"] - counts["phase_disambiguate"]["J"]
        self.assertEqual(delta, 73)
        self.assertIn(f"{100 * delta / counts['n']:.2f}".replace(".", ","), self.text)

    def test_line_network_validation(self):
        run = read(ROOT / "results/line-net/run.json")
        epoch, = [item for item in run["history"] if item["epoch"] == run["selected"]]
        validation = epoch["validation"]
        for score in (validation["clip"]["f1"], validation["overlap"]["f1"], validation["mean_f1"]):
            self.assertIn(f"{score:.3f}".replace(".", ","), self.text)

    def test_sources(self):
        body, refs = self.text.split("## Литература")
        original, english = refs.split("## References")
        cited = list(dict.fromkeys(re.findall(r"\[(\d+)(?:, с\.\s*\d+–\d+)?\]", body)))
        self.assertEqual(cited, [str(i) for i in range(1, 9)])
        self.assertEqual(original.strip(), english.strip())
        self.assertEqual(len(set(re.findall(r"https://doi.org/([^)]+)", original))), 8)
