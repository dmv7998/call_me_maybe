"""Tests for src/prompt.py."""

from src.models import FunctionDefinition, ParameterSpec
from src.prompt import build_prompt, describe_function

ADD = FunctionDefinition(
    name="fn_add_numbers",
    description="Add two numbers.",
    parameters={
        "a": ParameterSpec(type="number"),
        "b": ParameterSpec(type="number"),
    },
)
GREET = FunctionDefinition(
    name="fn_greet",
    description="Greet someone.",
    parameters={"name": ParameterSpec(type="string")},
)


def test_describe_function() -> None:
    assert describe_function(ADD) == (
        "- fn_add_numbers(a: number, b: number): Add two numbers."
    )


def test_describe_function_without_parameters() -> None:
    ping = FunctionDefinition(name="fn_ping", parameters={})
    assert describe_function(ping) == "- fn_ping(): "


def test_build_prompt() -> None:
    prompt = build_prompt([ADD, GREET], "Greet shrek")
    assert describe_function(ADD) in prompt
    assert describe_function(GREET) in prompt
    assert "<|im_start|>user\nGreet shrek<|im_end|>" in prompt
    assert prompt.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")
