"""Command-line argument parsing for the application."""

import argparse
from collections.abc import Sequence


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse input paths, model selection, and logging options."""
    parser = argparse.ArgumentParser(
        description=(
            "Convert natural-language requests into schema-constrained "
            "function calls."
        )
    )
    parser.add_argument(
        "--functions-definition",
        "--functions_definition",
        dest="functions_definition",
        default="data/input/functions_definition.json",
        help="Path to the JSON file containing function definitions.",
    )
    parser.add_argument(
        "--input",
        default="data/input/function_calling_tests.json",
        help="Path to the JSON file containing input prompts.",
    )
    parser.add_argument(
        "--output",
        default="data/output/function_calling_results.json",
        help="Path where generated function calls will be saved.",
    )
    parser.add_argument(
        "--model",
        default="Qwen/Qwen3-0.6B",
        help="Hugging Face model identifier.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable detailed generation diagnostics.",
    )
    return parser.parse_args(argv)


if __name__ == "__main__":
    print(parse_args())
