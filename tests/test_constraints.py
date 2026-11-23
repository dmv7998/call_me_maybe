"""Tests for src/constraints.py."""

from src.constraints import (AFTER_BACKSLASH, CLOSED, IN_STRING, OPENING,
                             build_tables, is_complete_number,
                             is_number_prefix, walk_string)
from src.vocab import Vocabulary


def test_number_prefix() -> None:
    for text in ["", "-", "12", "12.", "-3.5", " ", " -", " 7"]:
        assert is_number_prefix(text, integer=False)
    for text in ["--", "1-", "1.2.", ".5", "a", "  ", "1 ", "- 1"]:
        assert not is_number_prefix(text, integer=False)
    assert not is_number_prefix("1.", integer=True)


def test_complete_number() -> None:
    assert is_complete_number("12", integer=False)
    assert is_complete_number("-3.5", integer=False)
    assert is_complete_number(" -2", integer=False)
    assert not is_complete_number(" ", integer=False)
    assert not is_complete_number("", integer=False)
    assert not is_complete_number("-", integer=False)
    assert not is_complete_number("12.", integer=False)
    assert not is_complete_number("3.5", integer=True)


def test_walk_string() -> None:
    assert walk_string(IN_STRING, b"hello") == IN_STRING
    assert walk_string(IN_STRING, b"hi\\") == AFTER_BACKSLASH
    assert walk_string(AFTER_BACKSLASH, b"nice") == IN_STRING
    assert walk_string(IN_STRING, b'hi"') == CLOSED
    assert walk_string(IN_STRING, b'\\"') == IN_STRING   # escaped quote
    assert walk_string(IN_STRING, b'",') is None        # quote not last
    assert walk_string(IN_STRING, b"a\nb") is None      # raw newline
    assert walk_string(AFTER_BACKSLASH, b"d") is None   # \d not valid
    assert walk_string(IN_STRING, "é".encode("utf-8")) == IN_STRING


def test_walk_string_opening() -> None:
    assert walk_string(OPENING, b' "') == IN_STRING
    assert walk_string(OPENING, b'"hi') == IN_STRING
    assert walk_string(OPENING, b' "*"') == CLOSED
    assert walk_string(OPENING, b'",') == IN_STRING     # opens, then ","
    assert walk_string(OPENING, b"hi") is None          # no quote
    assert walk_string(OPENING, b" ") is None


def test_build_tables() -> None:
    vocab = Vocabulary(tokens=[b"12", b"-", b"a", b'"', b"\\", None, b"1a",
                               b"d+"])
    tables = build_tables(vocab)
    assert [token_id for token_id, _ in tables.number_tokens] == [0, 1]
    assert tables.string_moves[OPENING][3] == IN_STRING
    assert 2 not in tables.string_moves[OPENING]
    assert tables.string_moves[IN_STRING][3] == CLOSED
    assert tables.string_moves[IN_STRING][4] == AFTER_BACKSLASH
    assert 2 not in tables.string_moves[AFTER_BACKSLASH]
    assert 5 not in tables.string_moves[IN_STRING]


def test_closers() -> None:
    vocab = Vocabulary(tokens=[b'",', b'"}', b']",', b'"', b",", b'"x,',
                               b'\\",'])
    closers = build_tables(vocab).closers
    assert sorted(closers[","]) == [0, 2]
    assert closers["}"] == [1]


def test_escape_repairs() -> None:
    vocab = Vocabulary(tokens=[b"d+", b"n", b'"', b"s", b"\n"])
    repairs = build_tables(vocab).escape_repairs
    assert repairs[0] == IN_STRING      # \d+  ->  \\d+
    assert repairs[3] == IN_STRING      # \s   ->  \\s
    assert 1 not in repairs             # \n is already valid
    assert 2 not in repairs             # \" is already valid
    assert 4 not in repairs             # \\n is already valid
