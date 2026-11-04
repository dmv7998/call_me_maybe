"""Read and validate the input JSON files."""
import json
from typing import Any
from pydantic import TypeAdapter, ValidationError
from src.models import FunctionDefinition, PromptItem


class InputError(Exception):
    """Raised when an input file is missing, unreadable or malformed."""


def read_json(path: str) -> Any:
    """Read a JSON file.
    Args:
        path: Path of the file to read.
    Returns:
        The parsed JSON content.
    Raises:
        InputError: If the file cannot be read or is not valid JSON.
    """
    try:
        with open(path, encoding="utf-8") as file:
            return json.load(file)
    except OSError as err:
        raise InputError(f"cannot read '{path}': {err.strerror}") from None
    except UnicodeDecodeError:
        raise InputError(f"'{path}' is not a UTF-8 text file") from None
    except json.JSONDecodeError as err:
        raise InputError(
            f"invalid JSON in '{path}' "
            f"(line {err.lineno}, column {err.colno}): {err.msg}"
        ) from None


def describe_error(err: ValidationError) -> str:
    """Turn a pydantic error into a short, readable message.
    Args:
        err: The validation error raised by pydantic.
    Returns:
        The first problem, e.g. "item 0 -> parameters -> a -> type: ...".
    """
    first = err.errors()[0]
    location = " -> ".join(
        f"item {part}" if isinstance(part, int) else str(part)
        for part in first["loc"]
    )
    if not location:
        return str(first["msg"])
    return f"{location}: {first['msg']}"


def load_functions(path: str) -> list[FunctionDefinition]:
    """Load and validate the function definitions file.
    Args:
        path: Path of the functions definition JSON file.
    Returns:
        The list of available functions.
    Raises:
        InputError: If the file is invalid, empty or has duplicate names.
    """
    data = read_json(path)
    try:
        functions = TypeAdapter(list[FunctionDefinition]).validate_python(data)
    except ValidationError as err:
        raise InputError(
            f"bad function definitions in '{path}': {describe_error(err)}"
        ) from None

    if not functions:
        raise InputError(f"'{path}' does not define any function")
    names = [function.name for function in functions]
    for name in names:
        if names.count(name) > 1:
            raise InputError(f"function '{name}' is defined twice")
    return functions


def load_prompts(path: str) -> list[PromptItem]:
    """Load and validate the prompts file.
    Args:
        path: Path of the prompts JSON file.
    Returns:
        The list of prompts to process (may be empty).
    Raises:
        InputError: If the file is invalid.
    """
    data = read_json(path)
    try:
        return TypeAdapter(list[PromptItem]).validate_python(data)
    except ValidationError as err:
        raise InputError(
            f"bad prompts in '{path}': {describe_error(err)}"
        ) from None
