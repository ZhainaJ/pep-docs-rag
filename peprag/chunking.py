"""Section-aware chunking: a chunk never crosses a section boundary and carries its location."""
from __future__ import annotations

from dataclasses import asdict, dataclass

from .corpus import Pep


@dataclass
class Chunk:
    id: str           # "pep-0008#4"
    pep: int
    pep_title: str
    status: str
    section: str
    text: str

    @property
    def citation(self) -> str:
        return f"PEP {self.pep} — {self.section}"

    @property
    def url(self) -> str:
        return f"https://peps.python.org/pep-{self.pep:04d}/"

    def embedding_text(self) -> str:
        # The title and section give the embedding context the raw paragraph lacks.
        return f"PEP {self.pep}: {self.pep_title}. {self.section}. {self.text}"

    def to_dict(self) -> dict:
        return asdict(self)


def _windows(paragraphs: list[str], max_words: int, overlap_words: int) -> list[str]:
    """Packs whole paragraphs into ~max_words windows; a too-long paragraph is cut by words."""
    pieces: list[str] = []
    for p in paragraphs:
        words = p.split()
        if len(words) <= max_words:
            pieces.append(p)
        else:
            step = max_words - overlap_words
            pieces += [" ".join(words[i:i + max_words]) for i in range(0, len(words), step)
                       if words[i:i + max_words]]
    windows, cur, cur_len = [], [], 0
    for p in pieces:
        n = len(p.split())
        if cur and cur_len + n > max_words:
            windows.append("\n\n".join(cur))
            # carry the last paragraph over if it is short, so context is not cut mid-thought
            tail = cur[-1] if len(cur[-1].split()) <= overlap_words else ""
            cur, cur_len = ([tail], len(tail.split())) if tail else ([], 0)
        cur.append(p)
        cur_len += n
    if cur:
        windows.append("\n\n".join(cur))
    return windows


def chunk_pep(pep: Pep, max_words: int = 220, overlap_words: int = 40) -> list[Chunk]:
    chunks: list[Chunk] = []
    for section in pep.sections:
        paragraphs = [p.strip() for p in section.text.split("\n\n") if p.strip()]
        for text in _windows(paragraphs, max_words, overlap_words):
            if len(text.split()) < 8:  # headings-only or stray fragments
                continue
            chunks.append(Chunk(id=f"pep-{pep.number:04d}#{len(chunks)}", pep=pep.number,
                                pep_title=pep.title, status=pep.status,
                                section=section.title, text=text))
    return chunks


def chunk_corpus(peps: list[Pep], **kwargs) -> list[Chunk]:
    return [c for pep in peps for c in chunk_pep(pep, **kwargs)]
