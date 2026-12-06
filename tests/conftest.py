import textwrap

import pytest

PEPS = {
    "pep-0008.rst": """\
        PEP: 8
        Title: Style Guide for Python Code
        Author: Guido van Rossum <guido@python.org>,
                Barry Warsaw <barry@python.org>
        Status: Active
        Type: Process
        Created: 05-Jul-2001


        Introduction
        ============

        This document gives coding conventions for the Python code comprising the
        standard library. See :pep:`the C style guide <7>` for C code.

        Maximum Line Length
        -------------------

        Limit all lines to a maximum of 79 characters. For flowing long blocks of text
        with fewer structural restrictions (docstrings or comments), the line length
        should be limited to 72 characters [#fn-hi]_.

        Naming Conventions
        ------------------

        Function names should be lowercase, with words separated by underscores as
        necessary to improve readability. Use ``snake_case`` for variables.

        Copyright
        =========

        This document has been placed in the public domain.
        """,
    "pep-0572.rst": """\
        PEP: 572
        Title: Assignment Expressions
        Status: Final
        Type: Standards Track
        Created: 28-Feb-2018


        Abstract
        ========

        This is a proposal for creating a way to assign to variables within an
        expression using the notation NAME := expr. The walrus operator assigns
        and returns the value. Example::

            if (n := len(a)) > 10:
                print(n)

        Copyright
        =========

        This document is placed in the public domain or under the
        CC0-1.0-Universal license, whichever is more permissive.
        """,
    "pep-0999.rst": """\
        PEP: 999
        Title: A PEP Without A Free Licence
        Status: Draft
        Type: Informational
        Created: 01-Jan-2026


        Abstract
        ========

        Secret proprietary content about line length that must never be indexed.
        """,
}


@pytest.fixture
def peps_dir(tmp_path):
    for name, text in PEPS.items():
        (tmp_path / name).write_text(textwrap.dedent(text), encoding="utf-8")
    return tmp_path
