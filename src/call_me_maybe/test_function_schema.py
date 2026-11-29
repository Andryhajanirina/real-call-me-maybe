"""Tests for function schema loading and argument normalization."""

import json

import pytest

from call_me_maybe.function_schema import FunctionSchema
from pathlib import Path
from typing import Any


@pytest.fixture
def schema(tmp_path: Path) -> FunctionSchema:
    """Implement the schema operation."""
    data = [
        {
            "name": "fn_test",
            "description": "Test function",
            "parameters": {
                "number_value": {"type": "number"},
                "int_value": {"type": "int"},
                "integer_value": {"type": "integer"},
                "string_value": {"type": "string"},
                "boolean_value": {"type": "boolean"},
                "array_value": {"type": "array"},
                "object_value": {"type": "object"},
            },
            "returns": {"type": "number"},
        }
    ]

    path = tmp_path / "functions.json"
    path.write_text(json.dumps(data), encoding="utf-8")

    return FunctionSchema(path)


def normalize_with_defaults(
        schema: FunctionSchema,
        parameters: dict[str, Any],
) -> dict[str, Any]:
    """Implement the normalize with defaults operation."""
    defaults = {
        "number_value": 2,
        "int_value": 2,
        "integer_value": 2,
        "string_value": "hello",
        "boolean_value": True,
        "array_value": [1, 2],
        "object_value": {"key": "value"},
    }
    defaults.update(parameters)

    return schema.normalize_parameters("fn_test", defaults)


def test_number_is_normalized_to_float(schema: FunctionSchema) -> None:
    """Test number is normalized to float."""
    result = normalize_with_defaults(
        schema,
        {"number_value": 2},
    )

    assert result["number_value"] == 2.0
    assert isinstance(result["number_value"], float)


@pytest.mark.parametrize("value", [2, 25.0])
def test_integer_types_are_normalized_to_int(
    schema: FunctionSchema,
    value: int | float,
) -> None:
    """Test integer types are normalized to int."""
    result = normalize_with_defaults(
        schema,
        {
            "int_value": value,
            "integer_value": value,
        },
    )

    assert isinstance(result["int_value"], int)
    assert isinstance(result["integer_value"], int)


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (26.4, 26),
        (26.5, 27),
        (26.6, 27),
        (34.5, 35),
        (-26.4, -26),
        (-26.5, -27),
        (-26.6, -27),
        (26, 26),
        (26.0, 26),
    ],
)
@pytest.mark.parametrize(
    "parameter_name",
    ["int_value", "integer_value"],
)
def test_integer_values_are_rounded(
    schema: FunctionSchema,
    value: int | float,
    expected: int,
    parameter_name: str,
) -> None:
    """Test integer values are rounded."""
    result = normalize_with_defaults(
        schema,
        {parameter_name: value},
    )

    assert result[parameter_name] == expected
    assert isinstance(result[parameter_name], int)


def test_boolean_is_rejected_as_number(
        schema: FunctionSchema
) -> None:
    """Test boolean is rejected as number."""
    with pytest.raises(ValueError):
        schema.normalize_parameters(
            "fn_test",
            {"number_value": True},
        )


def test_other_types_are_preserved(
        schema: FunctionSchema
) -> None:
    """Test other types are preserved."""
    result = normalize_with_defaults(
        schema,
        {
            "string_value": "hello",
            "boolean_value": True,
            "array_value": [1, 2],
            "object_value": {"key": "value"},
        },
    )

    assert result["string_value"] == "hello"
    assert result["boolean_value"] is True
    assert result["array_value"] == [1, 2]
    assert result["object_value"] == {"key": "value"}


def test_unknown_function_is_rejected(
        schema: FunctionSchema
) -> None:
    """Test unknown function is rejected."""
    with pytest.raises(ValueError):
        schema.normalize_parameters("unknown", {})


def test_unknown_parameter_is_rejected(
        schema: FunctionSchema
) -> None:
    """Test unknown parameter is rejected."""
    with pytest.raises(ValueError):
        schema.normalize_parameters(
            "fn_test",
            {"unknown_value": 10},
        )


def test_missing_parameter_is_rejected(
        schema: FunctionSchema
) -> None:
    """Test missing parameter is rejected."""
    with pytest.raises(ValueError, match="Missing parameter"):
        schema.normalize_parameters(
            "fn_test",
            {"number_value": 2},
        )


def test_get_function_parameters_preserves_schema_order(
    schema: FunctionSchema,
) -> None:
    """Test get function parameters preserves schema order."""
    result = schema.get_function_parameters("fn_test")

    assert result == [
        ("number_value", "number"),
        ("int_value", "int"),
        ("integer_value", "integer"),
        ("string_value", "string"),
        ("boolean_value", "boolean"),
        ("array_value", "array"),
        ("object_value", "object"),
    ]


def test_get_function_parameters_rejects_unknown_function(
    schema: FunctionSchema,
) -> None:
    """Test get function parameters rejects unknown function."""
    with pytest.raises(ValueError, match="Unknown function"):
        schema.get_function_parameters("unknown")


def test_normalize_integer_parameters_round_half_up(
    schema: FunctionSchema,
) -> None:
    """Test normalize integer parameters round half up."""
    parameters = {
        "number_value": 1,
        "int_value": 26.5,
        "integer_value": 34.5,
        "string_value": "hello",
        "boolean_value": True,
        "array_value": [],
        "object_value": {},
    }

    result = schema.normalize_parameters(
        "fn_test",
        parameters,
    )

    assert result["int_value"] == 27
    assert result["integer_value"] == 35


@pytest.mark.parametrize(
    "value",
    [float("nan"), float("inf"), float("-inf"), 10**1000],
)
def test_non_finite_numbers_are_rejected(
    schema: FunctionSchema,
    value: int | float,
) -> None:
    """Test that non-finite and unrepresentably large numbers are rejected."""
    with pytest.raises(ValueError, match="finite number"):
        normalize_with_defaults(schema, {"number_value": value})
