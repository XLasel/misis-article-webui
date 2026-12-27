"""Check the article entry points, local references and offline demonstration."""
import re
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import unquote, urlsplit

from scripts.build_demo import ROOT, build


class DeliveryTests(unittest.TestCase):
    def test_entry_points(self):
        for name in ('paper/WebUI-MISIS.pdf', 'paper/journal/WebUI-journal.pdf'):
            self.assertTrue((ROOT / name).read_bytes().startswith(b'%PDF-'))
        title = (ROOT / 'paper/draft_ru.md').read_text(encoding='utf-8').splitlines()[0]
        self.assertEqual((ROOT / 'README.md').read_text(encoding='utf-8').splitlines()[0], title)
        self.assertTrue((ROOT / 'configs/yolo26n_baseline.yaml').is_file())

    def test_misis_abstract_and_references(self):
        tex = (ROOT / 'article.tex').read_text(encoding='utf-8')
        body, bibliography = tex.split(r'\begin{thebibliography}')
        self.assertIn(r'\abstract{В работе ', body)
        first_mentions = list(dict.fromkeys(re.findall(r'\\cite\{([^}]+)\}', body)))
        self.assertEqual(first_mentions, re.findall(r'\\bibitem\{([^}]+)\}', bibliography))
        for label in re.findall(r'\\label\{((?:fig|tab):\d+)\}', body):
            with self.subTest(label=label):
                self.assertLess(body.index(r'\ref{' + label + '}'),
                                body.index(r'\label{' + label + '}'))

    def test_printed_references(self):
        tex = (ROOT / 'article.tex').read_text(encoding='utf-8')
        body, bibliography = tex.split(r'\begin{thebibliography}')
        self.assertNotRegex(body, r'https?://')
        records = dict(re.findall(r'\\bibitem\{([^}]+)\} (.+)', bibliography))
        for key, entry in records.items():
            if 'URL:' in entry:
                with self.subTest(key=key):
                    self.assertRegex(entry, r'URL: \\url\{https://[^}]+\} \(дата обращения: \d\d\.\d\d\.\d{4}\)')
                    if 'DOI:' not in entry:
                        self.assertIn(' : [сайт]', entry)
        iclr = records['liao2024mismatch']
        self.assertIn('Liao,', iclr)
        self.assertIn('International Conference on Learning Representations', iclr)
        self.assertIn('ICLR Proceedings : [сайт]', iclr)
        for key in ('ismailova2026ui', 'chetvertkov2026ui'):
            with self.subTest(key=key):
                entry = records[key].replace(r'\textquotedbl{}', '"')
                self.assertIn('кафедры "Инженерной кибернетики"', entry)
                self.assertIn('университет "МИСИС"', entry)
                self.assertRegex(entry, r'EDN~[A-Z]{6}\.$')

    def test_article_terminology(self):
        tex = (ROOT / 'article.tex').read_text(encoding='utf-8')
        body, refs = tex.split(r'\begin{thebibliography}')
        # Check rendered prose, captions and headings, excluding source keys.
        visible = re.sub(r'\\cite\{[^}]+\}', '', body)
        self.assertNotRegex(visible, r'(?i)scikit-image|rapidocr|ultralytics|WebUI-Anomaly-Synth')
        self.assertNotRegex(visible, r'\b(?:[HCJ]|F_?1)\b')
        for label in ('Попадания', 'Сигналы на контроле', 'Совместные успехи'):
            self.assertIn(label, visible)
        self.assertIn('среднее гармоническое точности и полноты', visible)
        for package in ('scikit-image', 'RapidOCR', 'Ultralytics'):
            self.assertIn(package, refs)

    def test_local_references(self):
        docs = [ROOT / 'README.md', ROOT / 'results/README.md', ROOT / 'data/README.md',
                ROOT / 'docs/RESEARCH_HISTORY.md', ROOT / 'paper/draft_ru.md',
                ROOT / 'results/shift-phase/README.md',
                ROOT / 'paper/journal/draft_ru.md', *ROOT.glob('experiments/*/*.md')]
        for source in docs:
            for link in re.findall(r'\]\(([^)\s]+)\)', source.read_text(encoding='utf-8')):
                url = urlsplit(link)
                if url.scheme or url.netloc:
                    continue
                with self.subTest(source=source.name, link=link):
                    target = source.parent / unquote(url.path) if url.path else source
                    self.assertTrue(target.exists(), str(target))
                    if not url.fragment:
                        continue
                    fragment = unquote(url.fragment)
                    text = target.read_text(encoding='utf-8')
                    if target.suffix == '.py':
                        span = re.fullmatch(r'L(\d+)(?:-L(\d+))?', fragment)
                        self.assertIsNotNone(span)
                        first, last = span.groups()
                        self.assertTrue(1 <= int(first) <= int(last or first) <= len(text.splitlines()))
                    else:
                        ids = re.findall(r'<a id="([^"]+)"', text)
                        for heading in re.findall(r'^#+ (.+)$', text, flags=re.MULTILINE):
                            ids.append(re.sub(r'[^\w -]', '', heading.lower()).replace(' ', '-'))
                        self.assertIn(fragment, ids)

    def test_demo(self):
        with TemporaryDirectory() as folder:
            page = Path(folder) / 'demo.html'
            build(page)
            html = page.read_text(encoding='utf-8')
            self.assertIn('data:image/png;base64,', html)
            self.assertNotIn('<script src=', html)
            for section in ('bounds', 'sites', 'shift'):
                self.assertIn(f'id="{section}"', html)
                self.assertIn(f'data-panel="{section}"', html)
            for metric in ('H', 'J'):
                self.assertIn(f'data-shift="{metric}"', html)
            self.assertIn('phase_disambiguate_verified', html)
