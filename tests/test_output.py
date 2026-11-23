"""Tests for src/output.py."""

import json
from pathlib import Path

import pytest

from src.models import FunctionCallResult
from src.output import OutputError, check_output, write_results

RESULT = FunctionCallResult(prompt="Add 2 and 3", name="fn_add_numbers",
                            parameters={"a": 2.0, "b": 3.0})


def test_write_results(tmp_path: Path) -> None:
    path = tmp_path / "new_folder" / "results.json"
    write_results(str(path), [RESULT])
    assert json.loads(path.read_text(encoding="utf-8")) == [{
        "prompt": "Add 2 and 3",
        "name": "fn_add_numbers",
        "parameters": {"a": 2.0, "b": 3.0},
    }]


def test_write_no_results(tmp_path: Path) -> None:
    path = tmp_path / "results.json"
    write_results(str(path), [])
    assert json.loads(path.read_text(encoding="utf-8")) == []


def test_check_output_keeps_existing_file(tmp_path: Path) -> None:
    path = tmp_path / "results.json"
    path.write_text("old", encoding="utf-8")
    check_output(str(path))
    assert path.read_text(encoding="utf-8") == "old"


def test_output_is_a_folder(tmp_path: Path) -> None:
    with pytest.raises(OutputError):
        check_output(str(tmp_path))
    with pytest.raises(OutputError):
        write_results(str(tmp_path), [RESULT])
