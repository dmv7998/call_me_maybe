"""Entry point: ``uv run python -m src [options]``."""
import argparse
import sys
import time
from src.constraints import build_tables
from src.generator import DecodingError, Generator
from src.llm import ModelError, load_model
from src.loader import InputError, load_functions, load_prompts
from src.output import OutputError, check_output, write_results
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
        check_output(args.output)
        llm = load_model()
        vocab = load_vocabulary(llm.vocab_path())
    except (InputError, OutputError, ModelError) as err:
        print(f"Error: {err}", file=sys.stderr)
        return 1

    tables = build_tables(vocab)
    results = []
    for number, item in enumerate(prompts, start=1):
        if not item.prompt.strip():
            print(f"[{number}/{len(prompts)}] skipped: empty prompt", 
                  file=sys.stderr)
            continue
        start = time.perf_counter()
        generator = Generator(llm=llm, vocab=vocab, tables=tables)
        try:
            result = generator.write_call(functions, item.prompt)
        except DecodingError as err:
            print(f"[{number}/{len(prompts)}] skipped: {err}",
                  file=sys.stderr)
            continue
        results.append(result)
        seconds = time.perf_counter() - start
        print(f"[{number}/{len(prompts)}] {result.name}  ({seconds:.1f}s)")

    try:
        write_results(args.output, results)
    except OutputError as err:
        print(f"Error: {err}", file=sys.stderr)
        return 1
    print(f"Wrote {len(results)} results to {args.output}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\nInterrupted.", file=sys.stderr)
        sys.exit(130)
