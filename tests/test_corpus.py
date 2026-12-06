from peprag.chunking import chunk_corpus
from peprag.corpus import clean_rst, load_corpus


def test_only_public_domain_peps_are_loaded(peps_dir):
    peps = load_corpus(peps_dir)
    assert sorted(p.number for p in peps) == [8, 572]


def test_header_and_sections(peps_dir):
    pep8 = next(p for p in load_corpus(peps_dir) if p.number == 8)
    assert pep8.title == "Style Guide for Python Code"
    assert pep8.status == "Active"
    assert [s.title for s in pep8.sections] == ["Introduction", "Maximum Line Length", "Naming Conventions"]


def test_rst_markup_is_removed():
    text = clean_rst("See :pep:`the C guide <7>` and :pep:`484`. Use ``x := 1`` [#fn-hi]_ [1]_. Example::")
    assert text == "See the C guide (PEP 7) and PEP 484. Use x := 1. Example:"


def test_chunks_keep_their_section(peps_dir):
    chunks = chunk_corpus(load_corpus(peps_dir))
    line = next(c for c in chunks if "79 characters" in c.text)
    assert line.citation == "PEP 8 — Maximum Line Length"
    assert line.url == "https://peps.python.org/pep-0008/"
    assert all("Copyright" != c.section for c in chunks)


def test_long_sections_are_split_with_overlap(peps_dir):
    from peprag.chunking import _windows

    paragraphs = [" ".join(f"w{i}_{j}" for j in range(30)) for i in range(20)]   # 600 words
    windows = _windows(paragraphs, max_words=100, overlap_words=40)
    assert len(windows) > 5
    assert all(len(w.split()) <= 130 for w in windows)
    assert windows[0].split("\n\n")[-1] == windows[1].split("\n\n")[0]   # carried-over paragraph
