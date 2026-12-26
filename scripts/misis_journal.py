"""Build the editable Russian journal draft with the repository's Word layout."""

import re
from pathlib import Path

from docx import Document
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH as Align
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.opc.constants import RELATIONSHIP_TYPE as RT
from docx.shared import Cm, Pt, RGBColor

from scripts.misis import PAPER, ROOT

INPUT = PAPER / "journal/draft_ru.md"
OUTPUT = ROOT / "build/journal/article.docx"
COLUMNS = {"Класс": (9, 3.5, 4.5), "Метод": (7, 3, 4, 3),
           "Вариант": (8.5, 2.6, 3.6, 2.3),
           "Серия": (5, 2.4, 2.5, 3.5, 3.6), "Метод-7": (6.8,) + (1.7,) * 6}


def element(name, **attrs):
    node = OxmlElement("w:" + name)
    for k, v in attrs.items():
        node.set(qn("w:" + k), str(v))
    return node


def configure(doc):
    section = doc.sections[0]
    section.page_width, section.page_height = Cm(21), Cm(29.7)
    section.left_margin = section.right_margin = Cm(2)
    section.top_margin = section.bottom_margin = Cm(2)
    section.header_distance = section.footer_distance = Cm(1.25)
    for name in ("Normal", "Title", "Heading 1", "Footer", "Caption"):
        style = doc.styles[name]
        style.font.name = "Times New Roman"
        style.font.size = Pt(12)
        style.font.color.rgb = RGBColor.from_string("000000")
        style.font.bold = name in ("Title", "Heading 1")
        style.font.italic = False
        for fonts in style.element.xpath(".//w:rFonts"):
            for key in list(fonts.attrib):
                if "theme" in key.lower():
                    del fonts.attrib[key]
            for key in ("ascii", "hAnsi", "cs", "eastAsia"):
                fonts.set(qn("w:" + key), "Times New Roman")
        for rule in style.element.xpath(".//w:pBdr"):
            rule.getparent().remove(rule)
        f = style.paragraph_format
        f.space_after = f.space_before = Pt(0)
        f.line_spacing = 1.0
        f.widow_control = True
    footer = section.footer.paragraphs[0]
    footer.alignment = Align.CENTER
    footer._p.append(element("fldSimple", instr="PAGE"))


def math_run(value, size):
    run = OxmlElement("m:r")
    props = element("rPr")
    props.append(element("sz", val=2 * size))
    run.append(props)
    token = OxmlElement("m:t")
    token.text = value
    run.append(token)
    return run


def equation(source, size):
    """Native inline Word math for the small set of formulas used here."""
    math = OxmlElement("m:oMath")
    if source == r"1/\sqrt{2}":
        math.append(math_run("1/", size))
        radical = OxmlElement("m:rad")
        props = OxmlElement("m:radPr")
        hidden = OxmlElement("m:degHide")
        hidden.set(qn("m:val"), "1")
        props.append(hidden)
        radical.append(props)
        radical.append(OxmlElement("m:deg"))
        base = OxmlElement("m:e")
        base.append(math_run("2", size))
        radical.append(base)
        math.append(radical)
    elif re.fullmatch(r"[HCJ]_[12]", source):
        subscript = OxmlElement("m:sSub")
        for field, value in zip(("e", "sub"), source.split("_")):
            part = OxmlElement("m:" + field)
            part.append(math_run(value, size))
            subscript.append(part)
        math.append(subscript)
    elif source in {"H", "C", "J", "J = H(1 - C)"}:
        math.append(math_run(source.replace(" ", "").replace("-", "−"), size))
    else:
        raise ValueError(f"Unknown journal formula: {source}")
    return math


def hyperlink(p, label, target, size):
    link = element("hyperlink")
    link.set(qn("r:id"), p.part.relate_to(target, RT.HYPERLINK, is_external=True))
    run = p.add_run(label)
    run.font.size = Pt(size)
    run.font.color.rgb = RGBColor.from_string("224B60")
    run.underline = True
    link.append(run._r)
    p._p.append(link)


def inline(p, text, *, size=12, bold=False):
    for part in re.split(r"(\$[^$]+\$|\*\*[^*]+\*\*|\[[^\]]+\]\(https://[^)]+\))", text):
        if match := re.fullmatch(r"\[([^\]]+)\]\((https://[^)]+)\)", part):
            hyperlink(p, *match.groups(), size)
        elif part.startswith("$") and part.endswith("$") and len(part) > 2:
            p._p.append(equation(part[1:-1], size))
        elif "$" in part:
            raise ValueError(f"Unmatched formula delimiter: {part}")
        elif part:
            strong = part.startswith("**")
            run = p.add_run(part[2:-2] if strong else part)
            if strong or bold:
                run.bold = True
            run.font.size = Pt(size)


def paragraph(doc, text, *, style="Normal", align=Align.JUSTIFY, indent=1.25, keep=False,
              before=0, after=0):
    p = doc.add_paragraph(style=style)
    p.alignment = align
    fmt = p.paragraph_format
    fmt.first_line_indent = Cm(indent)
    fmt.space_before, fmt.space_after = Pt(before), Pt(after)
    fmt.keep_with_next = keep
    inline(p, text)
    return p


def author_block(doc, names, institution):
    # Both authors share the same institutional note below the byline.
    for line, size in ((names.strip("*"), 12), (institution, 10)):
        p = paragraph(doc, "", align=Align.CENTER, indent=0, keep=True, after=5)
        for token in re.split("(¹)", line):
            if token:
                run = p.add_run("1" if token == "¹" else token)
                run.font.size = Pt(size)
                run.font.superscript = token == "¹"
                run.bold = size == 12
                run.italic = size == 10


def table(doc, lines):
    rows = [[s.strip() for s in line.strip("|").split("|")] for line in lines]
    del rows[1]
    cols = COLUMNS["Метод-7" if len(rows[0]) == 7 else rows[0][0]]
    tb = doc.add_table(rows=len(rows), cols=len(cols))
    tb.autofit = False
    for col, w in zip(tb.columns, cols):
        col.width = Cm(w)
    borders = element("tblBorders")
    for border in ("top", "bottom", "insideH", "left", "right", "insideV"):
        if border in ("top", "bottom"):
            borders.append(element(border, val="single", sz=7, color="242321"))
        elif border == "insideH":
            borders.append(element(border, val="single", sz=4, color="D2CFCB"))
        else:
            borders.append(element(border, val="nil"))
    tb._tbl.tblPr.append(borders)
    for i, row in enumerate(rows):
        if len(row) != len(cols):
            raise ValueError(f"Unexpected table width in {row}")
        tr = tb.rows[i]._tr.get_or_add_trPr()
        tr.append(element("cantSplit"))
        if i == 0:
            tr.append(element("tblHeader"))
        for j, (cell, value, w) in enumerate(zip(tb.rows[i].cells, row, cols)):
            cell.width = Cm(w)
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            if i == 0:
                rule = element("tcBorders")
                rule.append(element("bottom", val="single", sz=5, color="5E5A56"))
                cell._tc.get_or_add_tcPr().append(rule)
            p = cell.paragraphs[0]
            p.alignment = Align.LEFT if i and not j else Align.CENTER
            fmt = p.paragraph_format
            fmt.space_before = fmt.space_after = Pt(1.5)
            fmt.keep_with_next = i < len(rows) - 1
            inline(p, value, size=11, bold=i == 0)


def reference(doc, line):
    prefix, doi, target = re.fullmatch(r"(.+ DOI )\[([^]]+)\]\((https://doi.org/[^)]+)\)\.", line).groups()
    p = paragraph(doc, prefix, indent=-.76, align=Align.LEFT, after=3)
    p.paragraph_format.left_indent = Cm(.76)
    p.paragraph_format.keep_together = True
    p.runs[0].text = re.sub(r"^(\d+\.) ", r"\1\t", prefix)
    hyperlink(p, doi, target, 12)
    p.add_run(".")


def build(path: Path = OUTPUT):
    doc = Document()
    configure(doc)
    source = INPUT.read_text(encoding="utf-8").strip()
    title, names, institution, *blocks = source.split("\n\n")
    paragraph(doc, title.removeprefix("# "), style="Title", indent=0,
              align=Align.CENTER, keep=True, after=5)
    author_block(doc, names, institution)
    for block in blocks:
        if block.startswith("## "):
            paragraph(doc, block[3:], style="Heading 1", indent=0,
                      align=Align.CENTER, keep=True, before=12, after=5)
        elif block.startswith("**Таблица "):
            label, caption = block[2:-2].split(". ", 1)
            paragraph(doc, label, align=Align.RIGHT, indent=0, before=5, keep=True)
            paragraph(doc, "**" + caption + "**", style="Caption", align=Align.CENTER,
                      indent=0, keep=True, after=4)
        elif block.startswith("|"):
            table(doc, block.splitlines())
        elif block.startswith("!["):
            caption, filename = re.fullmatch(r"!\[(.+)\]\(\.\./figures/([-\w]+\.png)\)", block).groups()
            p = paragraph(doc, "", align=Align.CENTER, indent=0, keep=True, before=5)
            p.add_run().add_picture(str(PAPER / "figures" / filename), width=Cm(16.6))
            paragraph(doc, caption, style="Caption", align=Align.CENTER, indent=0, after=4)
        elif re.match(r"\d+\. ", block):
            for line in block.splitlines():
                reference(doc, line)
        else:
            paragraph(doc, block)
    doc.core_properties.title = title.removeprefix("# ")
    doc.core_properties.author = names.strip("*").replace("¹", "")
    doc.core_properties.subject = "Русская редакция для обсуждения"
    length = sum(len(n.text or "") for n in doc._element.xpath(".//w:t | .//m:t"))
    if not 10000 <= length <= 20000 or len(doc.tables) != 5 or len(doc.inline_shapes) != 3:
        raise ValueError(f"Unexpected manuscript size or layout: {length} characters")
    path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(path)
    print(f"{path.name}: {length} characters, {len(doc.tables)} tables, {len(doc.inline_shapes)} figures")


if __name__ == "__main__":
    build()
