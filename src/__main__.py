"""Entry point: ``uv run python -m src [options]``."""
import argparse
import sys
from src.generator import Generator
from src.llm import ModelError, load_model
from src.loader import InputError, load_functions, load_prompts
from src.prompt import build_prompt
from src.vocab import load_vocabulary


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
        llm = load_model()
        vocab = load_vocabulary(llm.vocab_path())
    except (InputError, ModelError) as err:
        print(f"Error: {err}", file=sys.stderr)
        return 1

    names = [function.name for function in functions]
    for item in prompts:
        generator = Generator(llm=llm, vocab=vocab)
        generator.force(build_prompt(functions, item.prompt))
        generator.force('{"name": "')
        name = generator.choose(names, end='"')
        print(f"{item.prompt!r} -> {name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
