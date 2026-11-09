"""Build the text the model reads before it writes the function call."""

from src.models import FunctionDefinition


def describe_function(function: FunctionDefinition) -> str:
    """Describe one function on a single line.

    Args:
        function: The function to describe.

    Returns:
        A line like "- fn_add_numbers(a: number, b: number): Add ...".
    """
    params = ", ".join(
        f"{name}: {spec.type}" for name, spec in function.parameters.items()
    )
    return f"- {function.name}({params}): {function.description}"


def build_prompt(functions: list[FunctionDefinition], request: str) -> str:
    """Build the full prompt in Qwen's chat format.

    The text ends right where the assistant's answer starts, so the
    next tokens the model writes are the JSON function call. The empty
    ``<think>`` block tells Qwen3 to skip its "thinking" phase.

    Args:
        functions: The functions the model may call.
        request: The user's natural-language request.

    Returns:
        The prompt text, ready to be encoded.
    """
    function_lines = "\n".join(describe_function(f) for f in functions)
    return (
        "<|im_start|>system\n"
        "You turn a user request into exactly one function call.\n"
        "Pick the function that best matches the request and take "
        "the argument values from the request.\n"
        "Rules:\n"
        "- Copy text from the request exactly: same letters, same "
        "upper/lower case, no extra spaces.\n"
        "- If the request describes a value instead of writing it, "
        'write the value itself (for example "a dash" -> "-").\n'
        "- A regex parameter is the pattern to search for, written as a "
        "regular expression (for example [A-Z]+ for capital letters, "
        "\\s+ for spaces).\n"
        "Available functions:\n"
        f"{function_lines}\n"
        'Answer only with JSON: {"name": ..., "parameters": {...}}'
        "<|im_end|>\n"
        f"<|im_start|>user\n{request}<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )
