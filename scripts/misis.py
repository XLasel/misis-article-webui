"""Build the MISIS source from the shared Markdown draft. Run as python -m scripts.misis."""

from __future__ import annotations

import argparse
from datetime import date
from hashlib import sha256
from pathlib import Path
import re
import tomllib

from scripts.misis_bibliography import manuscript_source, markdown_references, render_bibliography

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "paper"
TEX = ROOT / "article.tex"
CLASS_HASH = "dc9b8a7607f87c452a11111a72dc8a5cc9177cc1f7298e41f0c6499c10ee384c"
ESCAPES = str.maketrans({
    **{c: "\\" + c for c in "#$%&{}"},
    "_": r"\_\allowbreak{}", "\\": r"\textbackslash{}",
    "~": r"\textasciitilde{}", "^": r"\textasciicircum{}",
    "κ": r"\ensuremath{\kappa}", "≥": r"\ensuremath{\geq}",
    "≈": r"\ensuremath{\approx}", "−": r"\ensuremath{-}",
})

# Identify each table by its header so a reordered draft keeps the correct captions.
TABLES = {
    ("Набор", "Объём", "Изменения и дефекты", "Как задан эталон"):
        ("Источники данных и единицы наблюдения", (17, 20, 29, 29)),
    ("Класс", "Целей", "Средняя точность"):
        ("Локализация на 294 тестовых снимках WebUI версии 2.2", (57, 14, 21)),
    ("Запуск", "Версия 2.1", "Версия 2.2", "Разность"):
        ("Отбор моделей на графическом процессоре T4. Средняя точность по девяти классам на общей валидационной выборке", (35, 17, 17, 21)),
    ("Вход или метод", "Запуск", "Попадания", "Ложные срабатывания", "Совместные успехи"):
        ("Сравнение методов в 120 сценариях Shift120", (26, 10, 15, 23, 21)),
    ("Метод или проверка", "Попадания", "Неточные рамки на сдвигах", "Сигналы на контроле", "Пропуски", "Точность, %", "Полнота, %", "Совместные успехи"):
        ("Локализация по 240 сравнениям Shift120. Ошибки на сдвигах и на контроле указаны раздельно",
         (24, 9, 11, 10, 9, 10, 10, 11)),
    ("Проверка пика", "Только сдвиг, блок", "Только сдвиг, строка", "Сдвиг и замена, блок", "Сдвиг и замена, строка", "Сигналы при замене без сдвига"):
        ("Локализация цены на копиях страниц 19 сайтов. Для каждого вида изменения выполнено 304 сравнения",
         (17, 13, 14, 14, 15, 20)),
    ("Метод", "Попадания по рамке элемента", "Попадания по рамке текста", "Совместные успехи по рамке элемента", "Совместные успехи по рамке текста"):
        ("Оценка по двум эталонам для 24 подписей серии Shift120. В каждой тройке даны результаты запусков 0, 1 и 2", (20, 17, 18, 20, 20)),
    ("Серия", "Сайтов", "Сигнал", "Первая", "Среди трёх"):
        ("Локализация на сайтах детектором YOLO26s по одному снимку. Показано число сайтов с сигналом и с попаданием первой рамкой или одной из трёх", (30, 12, 14, 16, 19)),
    ("Метод", "Попадания из 16", "Сигналы на контроле из 16", "Совместные успехи из 16", "Попадания из 9", "Сигналы на контроле из 9", "Совместные успехи из 9"):
        ("Проверка на 25 сайтах. Для обрывов и наложений по порядку указано число сайтов с попаданием, сигналом на контроле и совместным успехом",
         (43, 24, 26)),
}

# Author illustrations are local PDFs. A checkout without them must still build.
LOCAL_FIGURES = {"paper/figures/local-source.pdf", "paper/figures/local-predictions.pdf"}


def escape(value: str) -> str:
    text = value.translate(ESCAPES).replace("1/√2", r"\ensuremath{1/\sqrt{2}}")
    # Geometry of the translated rectangle. Treat the full expression as one math span.
    geometry = {"U": "U", "d": "d", "U ∩ (U + d)": r"U \cap (U + d)"}
    text = re.sub(r"\bU ∩ \(U \+ d\)|\b[Ud]\b",
                  lambda m: r"\ensuremath{" + geometry[m[0]] + "}", text)
    text = re.sub(r"(?<=\d) (?=\d{3}\b|\\%)", r"\\,", text)
    return re.sub(r"\b(\d+) × (\d+)\b", r"\\ensuremath{\1\\times\2}", text)


def resources(meta: dict) -> tuple[str, str]:
    """Add only confirmed resource records, with access dates, after the cited papers."""
    sentences, items = [], []
    for key, title, lead in (
        ("dataset", "WebUI. Синтетические данные и разметка", "Снимки и разметка WebUI версий 2.1 и 2.2 доступны"),
        ("code", "WebUI. Код экспериментов", "Код и прогнозы по всем 120 сценариям Shift120 опубликованы"),
        ("demo", "Shift120. Снимки, разметка и программа проверки 83 сценариев",
         "Для повторного запуска на изображениях доступны 83 из этих сценариев без сторонних фотографий"),
    ):
        url, checked = meta[key]["url"], meta[key]["checked"]
        if not (url or checked):
            continue
        if not re.fullmatch(r"https://[a-zA-Z0-9.-]+/[-a-zA-Z0-9._/]+", url):
            raise ValueError(f"Expected a direct HTTPS URL for {key}")
        day = date.fromisoformat(checked).strftime("%d.%m.%Y")
        sentences.append(lead + rf"~\cite{{webui-{key}}}.")
        items.append(rf"\bibitem{{webui-{key}}} {title} // GitHub : [сайт]. --- {checked[:4]}. "
                     rf"--- URL: \url{{{url}}} (дата обращения: {day}).")
    return " ".join(sentences), "\n".join(items)


class Manuscript:
    def __init__(self, check: bool):
        self.check = check
        self.citations = []
        self.table_count = self.figure_count = 0

    def inline(self, nodes: list[dict]) -> str:
        # Mistune may split a reference across several adjacent text nodes.
        parts = []
        for node in nodes:
            kind = node["type"]
            if kind in ("text", "codespan"):
                parts.append(escape(node["raw"]))
            elif kind in ("strong", "emphasis", "block_text", "paragraph"):
                content = self.inline(node["children"])
                cmd = {"strong": "textbf", "emphasis": "emph"}.get(kind)
                parts.append(rf"\{cmd}{{{content}}}" if cmd else content)
            elif kind == "link" and node["attrs"]["url"].startswith("../"):
                parts.append(self.inline(node["children"]))
            elif kind in ("softbreak", "linebreak"):
                parts.append(" ")
            else:
                raise ValueError(f"Unsupported inline node: {kind}")

        def cite(match):
            self.citations.append(match[1])
            return rf"~\cite{{{match[1]}}}"

        return re.sub(r" ?\[@([\w.:-]+)\]", cite, "".join(parts))

    def table(self, node: dict) -> str:
        head, body = node["children"]
        header = tuple("".join(n["raw"] for n in cell["children"]) for cell in head["children"])
        if header not in TABLES:
            raise ValueError(f"Define a caption and widths for {header!r} in TABLES")
        title, widths = TABLES[header]
        self.table_count += 1
        label = f"tab:{self.table_count}"
        # Keep each group of site counts together in one printed column.
        triplets = header[1:4] == ("Попадания из 16", "Сигналы на контроле из 16", "Совместные успехи из 16")
        headings = ("Метод", "Обрывы (16)", "Наложения (9)") if triplets else header
        wide = header[0] == "Набор" or (len(widths) > 4 and header[0] != "Серия")
        env = "table*" if wide else "table"
        cols = "".join(
            (r">{\raggedright\arraybackslash}" if i == 0 else r">{\centering\arraybackslash}")
            + f"p{{0.{width:02d}\\linewidth}}" for i, width in enumerate(widths)
        )
        lines = [rf"\begin{{{env}}}[{'t' if wide else 'htbp'}]", r"\centering\footnotesize",
                 rf"\caption{{{escape(title)}}}\label{{{label}}}",
                 r"\setlength{\tabcolsep}{2pt}", r"\renewcommand{\arraystretch}{1.1}",
                 rf"\begin{{tabular}}{{@{{}}{cols}@{{}}}}", r"\toprule",
                 " & ".join(escape(s) for s in headings) + r" \\", r"\midrule"]
        for row in body["children"]:
            cells = [self.inline(cell["children"]) for cell in row["children"]]
            if triplets:
                cells = [cells[0], " / ".join(cells[1:4]), " / ".join(cells[4:])]
            lines.append(" & ".join(cells) + r" \\")
        lines.extend([r"\bottomrule", r"\end{tabular}"])
        if header[0] == "Вход или метод":
            note = ("Для детектора YOLO26n при пороге 0,03 доля совместных успехов по двум снимкам без карты разности "
                    "составила 4,7 %, по одному — 7,2 %. Разность долей равна −2,50 процентного пункта "
                    "(95%-й доверительный интервал от −6,39 до 1,39 процентного пункта).")
            lines.append(r"\par\smallskip\parbox{0.95\linewidth}{" + escape(note) + "}")
        if header[0] == "Класс":
            note = ("Детектор подал сигнал на 115 из 147 изменённых и на 13 из 147 исходных страниц. "
                    "Доверительные интервалы для долей по методу Уилсона при уровне 95 % составили "
                    "соответственно 70,89–84,14 % и 5,24–14,54 %.")
            lines.append(r"\par\smallskip\parbox{0.95\linewidth}{" + escape(note) + "}")
        lines.append(rf"\end{{{env}}}")
        return "\n".join(lines)

    def figure(self, node: dict) -> str:
        url = node["attrs"]["url"]
        if not re.fullmatch(r"figures/[\w-]+\.(svg|png|jpg|pdf)", url):
            raise ValueError(f"Expected a local figure under paper/figures: {url}")
        source = PAPER / url
        target = source
        local = source.relative_to(ROOT).as_posix() in LOCAL_FIGURES
        fingerprint = "" if local else sha256(source.read_bytes()).hexdigest()
        if source.suffix == ".svg":
            target = source.with_suffix(".png")
            # Fonts differ by OS. Use the committed PNG on CI and verify both input hashes.
            current = TEX.read_text("utf-8") if TEX.exists() else ""
            if not self.check and (not target.exists() or "% SHA256 " + fingerprint not in current):
                from resvg_py import svg_to_bytes
                target.write_bytes(svg_to_bytes(svg_string=source.read_text("utf-8"), zoom=2))
            fingerprint += " " + sha256(target.read_bytes()).hexdigest()
        self.figure_count += 1
        caption = re.sub(r"^Рисунок \d+\.\s*", "", self.inline(node["children"])).rstrip(".")
        label = f"fig:{self.figure_count}"
        return "\n".join((
            "% Local " + source.relative_to(ROOT).as_posix() if local else "% SHA256 " + fingerprint,
            r"\begin{figure*}[t]", r"\centering",
            r"\includegraphics[width=0.95\textwidth]{" + target.relative_to(ROOT).as_posix() + "}",
            rf"\caption{{{caption}}}\label{{{label}}}", r"\end{figure*}",
        ))

    def block(self, node: dict) -> str:
        kind, children = node["type"], node["children"]
        if kind == "heading":
            title = re.sub(r"^\d+(?:\.\d+)*\.?\s+", "", self.inline(children))
            cmd = {2: "section", 3: "subsection", 4: "subsubsection"}[node["attrs"]["level"]]
            title = {"Связанные работы": "Обзор работ", "Выводы": "Заключение"}.get(title, title)
            return rf"\{cmd}{{{title}}}"
        if kind == "paragraph":
            if len(children) == 1 and children[0]["type"] == "image":
                return self.figure(children[0])
            paragraph = self.inline(children)
            if paragraph.startswith("|"):
                raise ValueError(f"Unparsed Markdown table: {paragraph[:80]}")
            return paragraph
        if kind == "table":
            return self.table(node)
        if kind == "list":
            env = "enumerate" if node["attrs"]["ordered"] else "itemize"
            return "\n".join([rf"\begin{{{env}}}",
                              *(r"\item " + self.inline(item["children"]) for item in children),
                              rf"\end{{{env}}}"])
        raise ValueError(f"Unsupported block: {kind}")


def strip_audit_links(markdown: str) -> str:
    """Drop trailing audit links but keep inline labels and table values."""
    markdown = re.sub(r"(?:^|(?<=\.)[ \t]+)(?:\[[^\]\n]+\]\(\.\./[^)\n]+\)"
                      r"(?:[ \t]+·[ \t]+)?)+[ \t]*$", "", markdown, flags=re.MULTILINE)
    markdown = markdown.replace(" (\x60docs/DATA_RULES_v2.2.md\x60)", "")
    return markdown


def render(markdown: str, bib: str, meta: dict, *, check: bool) -> str:
    import mistune

    markdown = strip_audit_links(manuscript_source(markdown))
    # The Markdown edition shows the same numbers as the MISIS class.
    # Leave numbering to LaTeX in print, including the references to tables.
    markdown = re.sub(r"(?m)^## [IVX]+\. ", "## ", markdown)
    markdown = re.sub(r"(?m)^### [A-Z]\. ", "### ", markdown)
    captions = re.findall(r"(?m)^\*\*Таблица ([IVX]+)\. (.+)\*\*$", markdown)
    numbers = "I II III IV V VI VII VIII IX".split()
    if [n for n, _ in captions] != numbers or re.findall(r"В таблице ([IVX]+) ", markdown) != numbers:
        raise ValueError("Check Roman table numbering and references in draft_ru.md")
    markdown = re.sub(r"(?m)^\*\*Таблица [IVX]+\. .+\*\*\n\n", "", markdown)
    markdown = re.sub(r"В таблице [IVX]+ ", "В таблице ", markdown)
    parser = mistune.create_markdown(renderer="ast", plugins=["table"])
    nodes = [n for n in parser(markdown) if n["type"] != "blank_line"]
    doc = Manuscript(check)
    title, heading, abstract, keywords, *body, literature = nodes
    if (title["type"] != "heading" or doc.block(heading) != r"\section{Аннотация}"
            or doc.block(literature) != r"\section{Литература}"):
        raise ValueError("Check title, abstract and bibliography boundaries in draft_ru.md")
    prefix = r"\textbf{Ключевые слова} — "
    phrases = doc.block(keywords)
    if not phrases.startswith(prefix):
        raise ValueError("Missing keyword line")
    lines = ["% !TEX program = xelatex", "% Generated by python -m scripts.misis",
             r"\documentclass{misisarticle}", r"\setcounter{dbltopnumber}{3}",
             r"\renewcommand{\dbltopfraction}{0.82}",
             r"\usepackage{flafter}"]
    for field in ("grnti", "asjc", "oecd"):
        lines.append(rf"\{field}{{{escape(meta[field])}}}")
    lines.append(r"\title{" + doc.inline(title["children"]) + "}")
    for author in meta["authors"]:
        lines.append(r"\misisauthor" + "".join("{" + escape(author[k]) + "}"
                     for k in ("name", "affiliation", "city", "email")))
    lines.extend([r"\abstract{" + doc.block(abstract) + "}",
                  r"\keywords{" + phrases.removeprefix(prefix) + "}",
                  r"\begin{document}", r"\clubpenalties 2 10000 0", r"\widowpenalties 2 10000 0", r"\maketitle"])
    for node in body:
        block = doc.block(node)
        if node["type"] == "table":
            header = tuple(cell["children"][0]["raw"] for cell in node["children"][0]["children"])
            if captions[doc.table_count - 1][1] != TABLES[header][0]:
                raise ValueError(f"Check caption for table {doc.table_count}")
            ref = rf"\ref{{tab:{doc.table_count}}}"
            if "В таблице " in lines[-1]:
                lines[-1] = lines[-1].replace("В таблице ", rf"В таблице~{ref} ", 1)
            elif lines[-1].endswith("."):
                lines[-1] = lines[-1][:-1] + rf" (табл.~{ref})."
            else:
                lines.append(rf"Распределение рамок по классам приведено в табл.~{ref}.")
        if block.startswith("% Local "):
            path, figure = block.removeprefix("% Local ").split("\n", 1)
            ref = rf" (рис.~\ref{{fig:{doc.figure_count}}})"
            lines[-1] = lines[-1].removesuffix(".") + rf"\IfFileExists{{{path}}}{{{ref}}}{{}}."
            block = rf"\IfFileExists{{{path}}}{{%" + "\n" + figure + "\n}{}"
        if block.startswith("% SHA256 "):
            lines[-1] = lines[-1].removesuffix(".") + rf" (рис.~\ref{{fig:{doc.figure_count}}})."
        lines.append(block)
    notes, entries = resources(meta)
    refs = render_bibliography(bib, doc.citations)
    if entries:
        lines.append(notes)
        refs = refs.replace(r"\end{thebibliography}", entries + "\n" + r"\end{thebibliography}")
    lines.extend([r"\renewcommand{\refname}{ЛИТЕРАТУРА}", refs, r"\end{document}"])
    return "\n\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="check the committed TeX and figures")
    args = parser.parse_args()
    if sha256((ROOT / "misisarticle.cls").read_bytes()).hexdigest() != CLASS_HASH:
        raise SystemExit("misisarticle.cls differs from the original MISIS class")
    draft = PAPER / "draft_ru.md"
    text = draft.read_text("utf-8")
    bib = (PAPER / "references.bib").read_text("utf-8")
    indexed = markdown_references(text, bib)
    meta = tomllib.loads((PAPER / "misis.toml").read_text("utf-8"))
    output = render(indexed, bib, meta, check=args.check)
    # This section follows the generated references and is omitted from the TeX source.
    links = [f"[{label}]({meta[key]['url']})" for key, label in
             (("dataset", "Набор данных и разметка"), ("code", "Код экспериментов"),
              ("demo", "Снимки и разметка 83 сценариев Shift120"))
             if meta[key]["url"]]
    if links:
        indexed += "\n## Материалы исследования\n\n" + " · ".join(links) + "\n"
    if args.check:
        if text != indexed:
            raise SystemExit("Stale citation numbers or bibliography. Run python -m scripts.misis")
        if not TEX.exists() or TEX.read_text("utf-8") != output:
            raise SystemExit("Stale article.tex or figure. Run python -m scripts.misis")
    else:
        if text != indexed:
            draft.write_text(indexed, encoding="utf-8", newline="\n")
        TEX.write_text(output, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
