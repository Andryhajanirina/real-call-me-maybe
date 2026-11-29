"""Tests for command-line argument parsing."""

from call_me_maybe.parsing import parse_args


def test_parse_args_uses_default_paths() -> None:
    """Test the default input, schema, and output paths."""
    args = parse_args([])
    assert args.functions_definition == "data/input/functions_definition.json"
    assert args.input == "data/input/function_calling_tests.json"
    assert args.output == "data/output/function_calling_results.json"
    assert args.model == "Qwen/Qwen3-0.6B"
    assert args.verbose is False


def test_parse_args_accepts_custom_paths_and_model() -> None:
    """Test custom paths and model selection."""
    args = parse_args([
        "--functions-definition", "schema.json",
        "--input", "prompts.json",
        "--output", "results.json",
        "--model", "custom/model",
        "--verbose",
    ])
    assert args.functions_definition == "schema.json"
    assert args.input == "prompts.json"
    assert args.output == "results.json"
    assert args.model == "custom/model"
    assert args.verbose is True


def test_parse_args_keeps_legacy_schema_option() -> None:
    """Test compatibility with the legacy underscore option."""
    args = parse_args(["--functions_definition", "schema.json"])
    assert args.functions_definition == "schema.json"
