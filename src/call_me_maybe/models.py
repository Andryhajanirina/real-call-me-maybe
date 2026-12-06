"""Pydantic models used to validate function schemas and results."""

from typing import Any, Literal

from pydantic import BaseModel, Field, ConfigDict


ParameterType = Literal[
    "string",
    "number",
    "int",
    "integer",
    "boolean",
    "array",
    "object",
]


class ParameterDefinition(BaseModel):
    """Describe a single function parameter.

    Attributes:
        type: JSON-compatible parameter type.
        description: Optional natural-language description.
    """

    type: ParameterType
    description: str = ""


class ReturnDefinition(BaseModel):
    """Describe the return type of a function."""

    type: ParameterType


class FunctionDefinition(BaseModel):
    """Represent one function available to the function-calling model."""

    name: str = Field(min_length=1)
    description: str = Field(min_length=1)
    parameters: dict[str, ParameterDefinition] = Field(default_factory=dict)
    returns: ReturnDefinition
    model_config = ConfigDict(extra="forbid")


class TestInput(BaseModel):
    """Represent one natural-language test prompt."""

    prompt: str
    model_config = ConfigDict(extra="forbid")


class FunctionCallResult(BaseModel):
    """Represent the generated function name and its normalized arguments."""

    prompt: str
    name: str
    parameters: dict[str, Any]
