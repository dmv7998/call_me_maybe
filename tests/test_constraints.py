"""Tests for src/constraints.py."""

from src.constraints import (AFTER_BACKSLASH, CLOSED, IN_STRING,
                             build_tables, is_complete_number,
                             is_number_prefix, walk_string)
from src.vocab import Vocabulary


def test_number_prefix() -> None:
    for text in ["", "-", "12", "12.", "-3.5"]:
        assert is_number_prefix(text, integer=False)
    for text in ["--", "1-", "1.2.", ".5", "a"]:
        assert not is_number_prefix(text, integer=False)
    assert not is_number_prefix("1.", integer=True)


def test_complete_number() -> None:
    assert is_complete_number("12", integer=False)
    assert is_complete_number("-3.5", integer=False)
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


def test_build_tables() -> None:
    vocab = Vocabulary(tokens=[b"12", b"-", b"a", b'"', b"\\", None, b"1a"])
    tables = build_tables(vocab)
    assert [token_id for token_id, _ in tables.number_tokens] == [0, 1]
    assert tables.string_moves[IN_STRING][3] == CLOSED
    assert tables.string_moves[IN_STRING][4] == AFTER_BACKSLASH
    assert 2 not in tables.string_moves[AFTER_BACKSLASH]
    assert 5 not in tables.string_moves[IN_STRING]
