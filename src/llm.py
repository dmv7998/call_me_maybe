"""Small wrapper around the provided SDK that uses plain Python types."""
from typing import Any
from pydantic import BaseModel
from llm_sdk import Small_LLM_Model


class ModelError(Exception):
    """Raised when the model or its files cannot be loaded."""


class LanguageModel(BaseModel):
    """The LLM seen as two operations: encode text, score the next tocken."""
    sdk: Any

    def encode(self, text: str) -> list[int]:
        """Turn text into token ids.
        Args:
            text: The text to encode.
        Returns:
            The token ids (the SDK returns a 2-D tensor; we unwrap it).
        """
        ids: list[int] = self.sdk.encode(text).tolist()[0]
        return ids

    def next_logits(self, ids: list[int]) -> list[float]:
        """Score every possible next token.
        Args:
            ids: All token ids so far (prompt + generated).
        Returns:
            One score (logit) per token id.
        """
        logits: list[float] = self.sdk.get_logits_from_input_ids(ids)
        return logits

    def vocab_path(self) -> str:
        """Return the path of the model's vocab.json.
        Raises:
            ModelError: If the file cannot be downloaded.
        """
        try:
            return str(self.sdk.get_path_to_vocab_file())
        except Exception as err:
            raise ModelError(f"cannot get the vocabulary: {err}") from None


def load_model() -> LanguageModel:
    """Load Qwen3-0.6B through the SDK.
    Returns:
        The wrapped model.
    Raises:
        ModelError: If loading fails (no network, no disk space, ...).
    """
    try:
        return LanguageModel(sdk=Small_LLM_Model())
    except Exception as err:
        raise ModelError(f"cannot load the model: {err}") from None
