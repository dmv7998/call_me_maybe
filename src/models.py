"""Pydantic models describing the input and output JSON files."""
from typing import Literal
from pydantic import BaseModel

ParamType = Literal["number", "integer", "string", "boolean"]
ParamValue = float | int | str | bool

class ParameterSpec(BaseModel):
    """Type description of one function parameter (or return value)."""
    
    type: ParamType


class FunctionDefinition(BaseModel):
    """A function the LLM is allowed to call."""

    name: str
    description: str = ""
    parameters: dict[str, ParameterSpec]
    returns: ParameterSpec | None = None


class PromptItem(BaseModel):
    """One natural-language request from the input file."""

    prompt: str


class FunctionCallResult(BaseModel):
    """One entry of the output file."""

    prompt: str
    name: str
    parameters: dict[str, ParamValue]