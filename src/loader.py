"""Read and validate the input JSON files."""
import json
from typing import Any
from pydantic import TypeAdapter, ValidationError
from src.models import FunctionDefinition, PromptItem