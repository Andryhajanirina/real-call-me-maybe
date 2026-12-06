"""Tests for command-line argument parsing."""

from pathlib import Path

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


def test_load_json_file_rejects_missing_file(tmp_path: Path) -> None:
    """Report a clear error when the requested JSON file is missing."""
    import pytest

    from call_me_maybe.parsing import load_json_file

    with pytest.raises(ValueError, match="not found"):
        load_json_file(tmp_path / "missing.json", "Input file")


def test_load_json_file_rejects_non_json_extension(tmp_path: Path) -> None:
    """Require JSON files to use the .json extension."""
    import pytest

    from call_me_maybe.parsing import load_json_file

    path = tmp_path / "prompts.txt"
    path.write_text("[]", encoding="utf-8")

    with pytest.raises(ValueError, match="'.json' extension"):
        load_json_file(path, "Input file")


def test_load_json_file_rejects_malformed_json(tmp_path: Path) -> None:
    """Report invalid JSON with its line and column."""
    import pytest

    from call_me_maybe.parsing import load_json_file

    path = tmp_path / "prompts.json"
    path.write_text('{"prompt": }', encoding="utf-8")

    with pytest.raises(ValueError, match=r"Invalid JSON.*line 1, column"):
        load_json_file(path, "Input file")


def test_load_json_file_rejects_invalid_utf8(tmp_path: Path) -> None:
    """Report files that cannot be decoded as UTF-8."""
    import pytest

    from call_me_maybe.parsing import load_json_file

    path = tmp_path / "prompts.json"
    path.write_bytes(b"\xff")

    with pytest.raises(ValueError, match="not valid UTF-8"):
        load_json_file(path, "Input file")


def test_load_json_file_accepts_valid_json(tmp_path: Path) -> None:
    """Read a valid JSON file."""
    from call_me_maybe.parsing import load_json_file

    path = tmp_path / "prompts.json"
    path.write_text('[{"prompt":"Hello"}]', encoding="utf-8")

    assert load_json_file(path, "Input file") == [{"prompt": "Hello"}]
