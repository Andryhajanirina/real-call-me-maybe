"""Load function definitions and normalize generated arguments."""

import json
import math
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from .models import FunctionDefinition, ParameterType


class FunctionSchema:
    """Provide indexed access to the runtime function definitions.

    Args:
        path: Path to the JSON file containing function definitions.
    """

    def __init__(self, path: str | Path) -> None:
        """Load, validate, and index the function definitions."""
        self.path = Path(path)

        try:
            with self.path.open("r", encoding="utf-8") as file:
                raw_data = json.load(file)
        except FileNotFoundError as error:
            raise ValueError(
                f"Function definition file not found: {self.path}"
            ) from error
        except json.JSONDecodeError as error:
            raise ValueError(
                f"Invalid JSON in function definition file: {self.path}"
            ) from error
        except OSError as error:
            raise ValueError(
                f"Unable to read function definition file: {self.path}"
            ) from error

        if not isinstance(raw_data, list):
            raise ValueError(
                "Function definition file must contain a JSON array."
            )

        try:
            self.functions = [
                FunctionDefinition.model_validate(item)
                for item in raw_data
            ]
        except ValidationError as error:
            raise ValueError(
                f"Invalid function definition in {self.path}: {error}"
            ) from error

        self.functions_by_name: dict[str, FunctionDefinition] = {}
        for function in self.functions:
            if function.name in self.functions_by_name:
                raise ValueError(
                    f"Duplicate function name: {function.name!r}"
                )
            self.functions_by_name[function.name] = function

        self.function_names = list(self.functions_by_name)
        self.parameters_by_function = {
            function.name: [
                (name, parameter.type)
                for name, parameter in function.parameters.items()
            ]
            for function in self.functions
        }

    @staticmethod
    def _is_finite_number(value: int | float) -> bool:
        """Return whether a numeric value is finite."""
        try:
            return math.isfinite(float(value))
        except (OverflowError, ValueError):
            return False

    def get_function(self, name: str) -> FunctionDefinition | None:
        """Return a function definition by name, if it exists."""
        return self.functions_by_name.get(name)

    def normalize_parameters(
        self,
        function_name: str,
        parameters: dict[str, Any],
    ) -> dict[str, Any]:
        """Validate and normalize generated values against a function schema.

        Integer parameters use decimal half-up rounding, so values ending
        in ``.5`` are rounded away from zero.
        """
        function = self.get_function(function_name)
        if function is None:
            raise ValueError(f"Unknown function: {function_name}")

        if not isinstance(parameters, dict):
            raise ValueError("Function parameters must be a JSON object.")

        expected_names = set(function.parameters)
        provided_names = set(parameters)
        unknown_names = provided_names - expected_names
        missing_names = expected_names - provided_names

        if unknown_names:
            unknown = ", ".join(sorted(unknown_names))
            raise ValueError(
                f"Unknown parameter(s) for function "
                f"{function_name!r}: {unknown}"
            )
        if missing_names:
            missing = ", ".join(sorted(missing_names))
            raise ValueError(
                f"Missing parameter(s) for function "
                f"{function_name!r}: {missing}"
            )

        normalized: dict[str, Any] = {}

        for name, value in parameters.items():
            parameter_type = function.parameters[name].type

            if parameter_type == "number":
                if isinstance(value, bool) or not isinstance(
                    value, (int, float)
                ):
                    raise ValueError(
                        f"Parameter {name!r} must be a number."
                    )
                if not self._is_finite_number(value):
                    raise ValueError(
                        f"Parameter {name!r} must be a finite number."
                    )
                normalized[name] = float(value)

            elif parameter_type in ("int", "integer"):
                if isinstance(value, bool) or not isinstance(
                    value, (int, float)
                ):
                    raise ValueError(
                        f"Parameter {name!r} must be an integer or number."
                    )
                if not self._is_finite_number(value):
                    raise ValueError(
                        f"Parameter {name!r} must be a finite number."
                    )
                try:
                    rounded = Decimal(str(value)).quantize(
                        Decimal("1"),
                        rounding=ROUND_HALF_UP,
                    )
                except InvalidOperation as error:
                    raise ValueError(
                        f"Parameter {name!r} cannot be rounded."
                    ) from error
                normalized[name] = int(rounded)

            elif parameter_type == "string":
                if not isinstance(value, str):
                    raise ValueError(
                        f"Parameter {name!r} must be a string."
                    )
                normalized[name] = value

            elif parameter_type == "boolean":
                if not isinstance(value, bool):
                    raise ValueError(
                        f"Parameter {name!r} must be a boolean."
                    )
                normalized[name] = value

            elif parameter_type == "array":
                if not isinstance(value, list):
                    raise ValueError(
                        f"Parameter {name!r} must be an array."
                    )
                normalized[name] = value

            elif parameter_type == "object":
                if not isinstance(value, dict):
                    raise ValueError(
                        f"Parameter {name!r} must be an object."
                    )
                normalized[name] = value

            else:
                raise ValueError(
                    f"Unsupported parameter type {parameter_type!r} "
                    f"for parameter {name!r}."
                )

        return normalized

    def get_function_names(self) -> list[str]:
        """Return all available function names in definition order."""
        return self.function_names.copy()

    def get_functions_description(self) -> str:
        """Build a compact, model-readable description of all functions."""
        descriptions = []

        for function in self.functions:
            parameters = ", ".join(
                f"{name}: {parameter.type}"
                for name, parameter in function.parameters.items()
            )
            descriptions.append(
                f"{function.name}({parameters}): {function.description}"
            )

        return "\\n".join(descriptions)

    def get_function_parameters(
        self,
        function_name: str,
    ) -> list[tuple[str, ParameterType]]:
        """Return a function's parameters in their declared order."""
        parameters = self.parameters_by_function.get(function_name)
        if parameters is None:
            raise ValueError(f"Unknown function: {function_name}")
        return parameters.copy()
