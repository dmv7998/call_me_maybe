"""Tests for src/vocab.py (no model needed)."""

import json
from pathlib import Path

import pytest

from src.loader import InputError
from src.vocab import byte_to_char_table, load_vocabulary, token_to_bytes


def write_vocab(tmp_path: Path, content: str) -> str:
    """Write a vocab file and return its path."""
    path = tmp_path / "vocab.json"
    path.write_text(content, encoding="utf-8")
    return str(path)


def test_table_covers_every_byte_once() -> None:
    table = byte_to_char_table()
    assert len(table) == 256
    assert len(set(table.values())) == 256


def test_known_characters() -> None:
    table = byte_to_char_table()
    assert table[ord(" ")] == "Ġ"
    assert table[ord("\n")] == "Ċ"
    assert table[ord("a")] == "a"


def test_token_to_bytes() -> None:
    assert token_to_bytes("Ġsum") == b" sum"
    assert token_to_bytes("Ċ") == b"\n"
    assert token_to_bytes('{"') == b'{"'
    assert token_to_bytes("Ã©") == "é".encode("utf-8")
    assert token_to_bytes("€") is None  # not in the byte table


def test_load_and_lookup(tmp_path: Path) -> None:
    mapping = {"What": 0, "Ġsum": 1, "Ã©": 2, "Ã": 4}
    vocab = load_vocabulary(write_vocab(tmp_path, json.dumps(mapping)))
    assert len(vocab.tokens) == 5
    assert vocab.text(1) == " sum"
    assert vocab.text(2) == "é"
    assert vocab.text(3) is None      # id missing from the file
    assert vocab.get_bytes(4) == b"\xc3"
    assert vocab.text(4) is None      # half of a character
    assert vocab.text(99) is None     # out of range


@pytest.mark.parametrize("content", [
    "not json",
    "[1, 2]",
    '{"a": -1}',
    '{"a": "x"}',
    "{}",
])
def test_bad_files(tmp_path: Path, content: str) -> None:
    with pytest.raises(InputError):
        load_vocabulary(write_vocab(tmp_path, content))


def test_missing_file() -> None:
    with pytest.raises(InputError):
        load_vocabulary("does/not/exist.json")
