"""Command-line argument parsing for the application."""

import argparse
import json
from pathlib import Path
from collections.abc import Sequence


def validate_json_output(path: str) -> str:
    """Validate that the output file has a .json extension."""
    output_path = Path(path)

    if output_path.suffix.lower() != ".json":
        raise ValueError(
            f"Output file must have a .json extension: {path}"
        )

    return path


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
        type=validate_json_output,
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


def load_json_file(path: str | Path, description: str) -> object:
    """Read a required UTF-8 JSON file with clear validation errors."""
    file_path = Path(path)

    if file_path.suffix.lower() != ".json":
        raise ValueError(
            f"{description} must have a '.json' extension: {file_path}"
        )

    if not file_path.exists():
        raise ValueError(f"{description} not found: {file_path}")

    if not file_path.is_file():
        raise ValueError(f"{description} is not a file: {file_path}")

    try:
        with file_path.open("r", encoding="utf-8") as file:
            return json.load(file)
    except json.JSONDecodeError as error:
        raise ValueError(
            f"Invalid JSON in {description.lower()}: {file_path} "
            f"(line {error.lineno}, column {error.colno})"
        ) from error
    except UnicodeDecodeError as error:
        raise ValueError(
            f"{description} is not valid UTF-8: {file_path}"
        ) from error
    except OSError as error:
        raise ValueError(
            f"Unable to read {description.lower()}: {file_path}"
        ) from error
