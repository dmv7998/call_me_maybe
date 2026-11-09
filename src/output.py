"""Write the results file."""
import json
from pathlib import Path
from src.models import FunctionCallResult


class OutputError(Exception):
    """Raised when the output file cannot be written."""


def check_output(path: str) -> None:
    """Fail early, before the slow work, if the file cannot be written.
    Creates the folder if needed. Opening in "a" (append) mode creates
    the file without erasing an existing one.
    Args:
        path: Where the results will be written.
    Raises:
        OutputError: If the folder or file cannot be created.
    """
    try:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a", encoding="utf-8"):
            pass
    except OSError as err:
        raise OutputError(f"Cannot write '{path}': {err.strerror}") from None


def write_results(path: str, results: list[FunctionCallResult]) -> None:
    """Write all results as one JSON array.
    Args:
        path: Where to write the file.
        results: One result per processed prompt.
    Raises:
        OutputError: If the file cannot be written.
    """
    data = [result.model_dump() for result in results]
    try:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as file:
            json.dump(data, file, indent=2, ensure_ascii=False)
            file.write("\n")
    except OSError as err:
        raise OutputError(f"Cannot write '{path}': {err.strerror}") from None
