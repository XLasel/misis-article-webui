"""Render cited records from paper/references.bib for the MISIS class.

Accept the manuscript's braced BibTeX fields, including multiline text and
one level of inner braces for capitalization. Reject unsupported input rather
than silently dropping part of the bibliography. The document loads xurl.
"""

from __future__ import annotations

import re
from datetime import datetime

_ENTRY = re.compile(r"@(article|inproceedings|misc)\s*\{\s*([\w.:-]+)\s*,\s*", re.I)
_FIELD = re.compile(r"(\w+)\s*=\s*\{((?:[^{}]|\{[^{}]*\})*)\}\s*(?:,\s*|(?=\}))")
_ESCAPES = str.maketrans({
    **{c: "\\" + c for c in "#$%&_"},
    '"': r"\textquotedbl{}",
    "\\": r"\textbackslash{}", "^": r"\textasciicircum{}", "~": r"\textasciitilde{}",
})


def _parse(text: str) -> dict[str, dict[str, str]]:
    records = {}
    rest = text.strip()
    while rest:
        header = _ENTRY.match(rest)
        if not header:
            raise ValueError(f"Unsupported BibTeX entry near {rest[:60]!r}")
        key = header[2]
        if key in records:
            raise ValueError(f"Duplicate BibTeX key: {key}")
        rest = rest[header.end():]
        fields = {}
        while not rest.startswith("}"):
            match = _FIELD.match(rest)
            if not match:
                raise ValueError(f"Invalid BibTeX field in {key} near {rest[:60]!r}")
            name = match[1].lower()
            if name in fields:
                raise ValueError(f"Duplicate field {name} in {key}")
            fields[name] = " ".join(match[2].split())
            rest = rest[match.end():]
        records[key] = fields
        rest = rest[1:].lstrip()
    return records


def _text(value: str) -> str:
    return value.replace("{", "").replace("}", "").translate(_ESCAPES)


def _author(name: str) -> str:
    family, comma, given = name.partition(",")
    if not comma:
        return _text(name)
    initials = "~".join("-".join(_text(i[0]) + "." for i in word.split("-") if i)
                        for word in given.split())
    return f"{initials}~{_text(family.strip())}"


def _access_date(fields: dict[str, str]) -> str:
    value = fields.get("urldate")
    if not value or not fields.get("url"):
        return ""
    if datetime.strptime(value, "%d.%m.%Y").strftime("%d.%m.%Y") != value:
        raise ValueError(f"Expected DD.MM.YYYY for urldate: {value}")
    return f" (дата обращения: {value})"


def _item(key: str, fields: dict[str, str]) -> str:
    for name in ("author", "title", "year"):
        if not fields.get(name):
            raise ValueError(f"Missing {name} in {key}")
    f = {name: _text(value) for name, value in fields.items()}
    authors = ", ".join(_author(name) for name in fields["author"].split(" and "))
    # Single-author papers in the department proceedings follow the MISIS example.
    if f.get("langid") == "russian" and " and " not in fields["author"] and all(
        f.get(k) for k in ("booktitle", "volume", "address", "publisher", "pages")
    ):
        entry = (
            f"{f['author']} {f['title']} / {authors} // {f['booktitle']}. "
            f"Выпуск~{f['volume']}. --- {f['address']}: {f['publisher']}, {f['year']}. "
            f"--- С.~{f['pages']}."
        )
        if f.get("edn"):
            entry += f" --- EDN~{f['edn']}."
        return r"\bibitem{" + key + "} " + entry
    body = f"{f['title']} / {authors}"
    venue = f.get("journal") or f.get("booktitle")
    if venue and f.get("site"):
        # Retain authors and venue for papers cited via an online proceedings site.
        body += f" // {venue}. {f['site']} : [сайт]"
    elif f.get("site"):
        body = f["title"]
        if f.get("archiveprefix"):
            family, given = fields["author"].split(" and ")[0].split(",", 1)
            body = f"{_text(family)},~{given.strip()[0]}. {body} / {authors}"
        body += f" // {f['site']} : [сайт]"
    elif venue:
        body += f" // {venue}"
    parts = [body, f["year"]]
    if f.get("volume"):
        parts.append("Vol.~" + f["volume"])
    if f.get("number"):
        parts.append("No.~" + f["number"])
    if f.get("pages"):
        parts.append("P.~" + f["pages"])
    if f.get("articleno"):
        parts.append("Art.~" + f["articleno"])
    if f.get("numpages"):
        parts.append(f["numpages"] + "~p")
    if f.get("eprint") and f.get("archiveprefix") and not f.get("site"):
        parts.append(f["archiveprefix"] + ":" + f["eprint"])
    for name, prefix in (("doi", r"10\.\d+/"), ("url", r"https?://")):
        if name in fields:
            target = fields[name]
            if not re.fullmatch(prefix + r"[^\s{}\\^]+", target):
                raise ValueError(f"Invalid {name} in {key}")
            if name == "doi":
                target = "https://doi.org/" + target
            parts.append(name.upper() + r": \url{" + target + "}")
    parts[-1] += _access_date(fields)
    return r"\bibitem{" + key + "} " + ". --- ".join(parts) + "."


_REF = re.compile(r"\[\[(\d+)\]\]\(#ref-([\w.:-]+)\)")
_INDEX = "\n\n<!-- generated from references.bib -->\n"


def manuscript_source(markdown: str) -> str:
    """Use the same citation keys for the print and GitHub editions."""
    body = markdown.split(_INDEX, 1)[0].rstrip()
    return _REF.sub(r"[@\2]", body) + "\n"


def markdown_references(markdown: str, bib_text: str) -> str:
    """Number links in reading order and generate a compact bibliography for GitHub."""
    records = _parse(bib_text)
    numbers: dict[str, int] = {}

    def link(match):
        key = match[1]
        if key not in records:
            raise ValueError(f"Unknown citation key: {key}")
        return f"[[{numbers.setdefault(key, len(numbers) + 1)}]](#ref-{key})"

    body = re.sub(r"\[@([\w.:-]+)\]", link, manuscript_source(markdown)).rstrip()
    if not body.endswith("## Литература") or not numbers:
        raise ValueError("Check references and the final bibliography heading")
    items = []
    for key, i in numbers.items():
        fields = records[key]
        title = fields["title"].replace("{", "").replace("}", "")
        doi, url = fields.get("doi"), fields.get("url")
        if doi:
            title = f"[{title}](https://doi.org/{doi})"
        if url:
            if doi:
                title += f". [Электронный ресурс]({url})"
            else:
                title = f"[{title}]({url})"
            title += _access_date(fields)
        if fields.get("edn"):
            title += f". — EDN {fields['edn']}"
        author = fields["author"].split(" and ")[0].partition(",")[0]
        if " and " in fields["author"]:
            author += " и др."
        items.append(f'{i}. <a id="ref-{key}"></a>{author} ({fields["year"]}). {title}.')
    return body + _INDEX + "\n" + "\n".join(items) + "\n"


def render_bibliography(bib_text: str, keys: list[str]) -> str:
    """Return one numbered item per distinct key in order of first citation."""
    records = _parse(bib_text)
    cited = list(dict.fromkeys(keys))
    missing = [key for key in cited if key not in records]
    if missing:
        raise ValueError(f"Unknown citation keys: {', '.join(missing)}")
    if not cited:
        raise ValueError("No citations in the manuscript")
    lines = [r"\begin{thebibliography}{" + str(len(cited)) + "}", r"\urlstyle{same}",
             r"\setlength{\itemsep}{1pt plus 0.5pt minus 1pt}"]
    lines.extend(_item(key, records[key]) for key in cited)
    lines.append(r"\end{thebibliography}")
    return "\n".join(lines)
