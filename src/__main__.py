"""Entry point: ``uv run python -m src [options]``."""
import argparse
import sys
from src.loader import InputError, load_functions, load_prompts


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments.
    Returns:
        The parsed arguments, with default paths filled in.
    """
    parser = argparse.ArgumentParser(
        description="Translate prompts into function calls using an LLM."
    )
    parser.add_argument(
        "--functions_definition",
        default="data/input/functions_definition.json",
        help="JSON file with the available functions",
    )
    parser.add_argument(
        "--input",
        default="data/input/function_calling_tests.json",
        help="JSON file with the prompts to process",
    )
    parser.add_argument(
        "--output",
        default="data/output/function_calling_results.json",
        help="where to write the results",
    )
    return parser.parse_args()


def main() -> int:
    """Run the program.
    Returns:
        The exit code: 0 on success, 1 on error.
    """
    args = parse_args()
    try:
        functions = load_functions(args.functions_definition)
        prompts = load_prompts(args.input)
    except InputError as err:
        print(f"Error: {err}", file=sys.stderr)
        return 1

    print(f"Loaded {len(functions)} functions and {len(prompts)} prompts")
    for function in functions:
        params = ", ".join(
            f"{name}: {spec.type}"
            for name, spec in function.parameters.items()
        )
        print(f" {function.name}({params})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
