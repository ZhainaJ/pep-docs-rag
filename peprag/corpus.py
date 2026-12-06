"""Loading PEPs: header parsing, licence filter, reStructuredText cleaning, section splitting."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

HEADER_RE = re.compile(r"^([A-Za-z-]+):\s*(.*)$")
UNDERLINE_RE = re.compile(r"^([=\-~^\"'`#*+])\1{2,}\s*$")


@dataclass
class Section:
    title: str
    text: str


@dataclass
class Pep:
    number: int
    title: str
    status: str
    type: str
    created: str
    sections: list[Section] = field(default_factory=list)

    @property
    def label(self) -> str:
        return f"PEP {self.number}"


def parse_header(lines: list[str]) -> tuple[dict, int]:
    """RFC-822 style header at the top of every PEP. Returns (fields, index of first body line)."""
    fields, key = {}, None
    for i, line in enumerate(lines):
        if not line.strip():
            return fields, i + 1
        m = HEADER_RE.match(line)
        if m and not line.startswith((" ", "\t")):
            key = m.group(1)
            fields[key] = m.group(2).strip()
        elif key:  # continuation line (e.g. a list of authors)
            fields[key] += " " + line.strip()
    return fields, len(lines)


_ROLE_PEP = re.compile(r":pep:`([^`<]*?)\s*<(\d+)(?:#[^>]*)?>`")
_ROLE_PEP_BARE = re.compile(r":pep:`(\d+)(?:#[^`]*)?`")
_ROLE_TITLE = re.compile(r":[\w:-]+:`([^`<]*?)\s*<[^>]*>`")
_ROLE = re.compile(r":[\w:-]+:`~?([^`]*)`")
_LINK = re.compile(r"`([^`<]+?)\s*<[^>]+>`__?")
_LITERAL = re.compile(r"``([^`]+)``")
_FOOTNOTE = re.compile(r"\s*\[(?:\d+|#[\w-]*|\*)\]_")
_EMPH = re.compile(r"(?<![\w*])\*{1,2}([^*\n]+?)\*{1,2}(?![\w*])")


def clean_rst(text: str) -> str:
    """Turns reStructuredText markup into plain text that reads well and tokenises well."""
    text = _ROLE_PEP.sub(lambda m: f"{m.group(1)} (PEP {m.group(2)})".strip(), text)
    text = _ROLE_PEP_BARE.sub(r"PEP \1", text)
    text = _ROLE_TITLE.sub(r"\1", text)
    text = _ROLE.sub(r"\1", text)
    text = _LINK.sub(r"\1", text)
    text = _LITERAL.sub(r"\1", text)
    text = _FOOTNOTE.sub("", text)
    text = _EMPH.sub(r"\1", text)
    text = re.sub(r"(?<=\S)::$", ":", text, flags=re.MULTILINE)        # "Example::" introduces a code block
    text = re.sub(r"^\s*::\s*$", "", text, flags=re.MULTILINE)
    out = []
    for line in text.splitlines():
        s = line.strip()
        # drop directive markers and link targets, keep the content below them
        if re.match(r"^\.\.\s+(\[[^\]]*\]|_[^:]*:|\|[^|]*\|)", s):
            continue
        if re.match(r"^\.\.\s+[\w-]+::", s):
            continue
        if s.startswith(":") and re.match(r"^:[\w-]+:\s", s) and len(s) < 80:  # directive options
            continue
        out.append(line.rstrip())
    return re.sub(r"\n{3,}", "\n\n", "\n".join(out)).strip()


def split_sections(lines: list[str]) -> list[Section]:
    """Splits the body at reST headings (a title line followed by =====, -----, ~~~~ ...)."""
    sections: list[Section] = []
    title, buf = "Abstract", []
    i = 0
    while i < len(lines):
        line = lines[i]
        nxt = lines[i + 1] if i + 1 < len(lines) else ""
        is_overline = UNDERLINE_RE.match(line) and i + 2 < len(lines) and UNDERLINE_RE.match(lines[i + 2])
        if is_overline and lines[i + 1].strip():
            heading, skip = lines[i + 1].strip(), 3
        elif line.strip() and UNDERLINE_RE.match(nxt) and len(nxt.strip()) >= len(line.strip()) - 2 \
                and not line.startswith((" ", "\t")):
            heading, skip = line.strip(), 2
        else:
            buf.append(line)
            i += 1
            continue
        if "\n".join(buf).strip():
            sections.append(Section(title, "\n".join(buf)))
        title, buf = heading, []
        i += skip
    if "\n".join(buf).strip():
        sections.append(Section(title, "\n".join(buf)))
    return sections


SKIP_SECTIONS = {"copyright", "references", "footnotes", "acknowledgements", "acknowledgments"}


def is_public_domain(text: str) -> bool:
    """Only PEPs whose Copyright section says public domain / CC0 are used.
    Looks at the text right after the "Copyright" heading (any underline style)."""
    m = re.search(r"\n[ \t]*Copyright\s*\n[=\-~^*#+\"'`]{3,}\s*\n", text)
    body = text[m.end():m.end() + 400].lower() if m else ""
    return "public domain" in body or "cc0" in body


def load_pep(path: Path) -> Pep | None:
    raw = path.read_text(encoding="utf-8")
    if not is_public_domain(raw):
        return None
    lines = raw.splitlines()
    header, start = parse_header(lines)
    if "PEP" not in header:
        return None
    sections = [Section(clean_rst(s.title), clean_rst(s.text)) for s in split_sections(lines[start:])
                if s.title.strip().lower() not in SKIP_SECTIONS]
    return Pep(number=int(header["PEP"]), title=header.get("Title", ""),
               status=header.get("Status", ""), type=header.get("Type", ""),
               created=header.get("Created", ""), sections=[s for s in sections if s.text])


def load_corpus(directory: str | Path, statuses: set[str] | None = None) -> list[Pep]:
    """Loads every public-domain PEP in `directory` (the peps/ folder of python/peps)."""
    peps = []
    for path in sorted(Path(directory).glob("pep-*.rst")):
        pep = load_pep(path)
        if pep and (statuses is None or pep.status in statuses):
            peps.append(pep)
    return peps
