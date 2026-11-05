"""Generate text token by token, allowing only valid tokens."""
import numpy as np
from pydantic import BaseModel
from src.llm import LanguageModel
from src.vocab import Vocabulary


class DecodingError(Exception):
    """Raised when no valid token is left to choose from."""


def pick_best(logits: list[float], allowed: list[int]) -> int:
    """Do one step of constrained decoding.
    Every token that is not allowed gets a score of -inf, so argmax
    can only return an allowed token.
    Args:
        logits: The model's score for every token id.
        allowed: The ids that keep the output valid.
    Returns:
        The allowed id with the highest score.
    Raises:
        DecodingError: If no allowed id exists.
    """
    valid = [token_id for token_id in allowed if token_id < len(logits)]
    if not valid:
        raise DecodingError("No valid token to choose from")
    scores = np.full(len(logits), -np.inf)
    scores[valid] = np.asarray(logits)[valid]
    return int(np.argmax(scores))


class Generator(BaseModel):
    """Builds the model's answer, one token at a time."""
    llm: LanguageModel
    vocab: Vocabulary
    ids: list[int] = []

    def force(self, text: str) -> None:
        """Append text that the model does not choose (prompt, JSON syntax).
        Args:
            text: The text to append.
        """
        self.ids += self.llm.encode(text)

    def choose(self, options: list[str], end: str) -> str:
        """Let the model write one of the options, followed by ``end``.
        Args:
            options: The allowed values, e.g. the function names.
            end: Text that closes the value, e.g. '"'. It stops one option
                from being cut short when it is the start of another
                (like "fn_add" and "fn_add_numbers").
        Returns:
            The option the model wrote (without ``end``).
        """
        targets = {(option + end).encode("utf-8"): option
                   for option in options}
        written = b""
        while written not in targets:
            remaining = [target[len(written):] for target in targets
                         if target.startswith(written)]
            if len(remaining) == 1 and self.finish(remaining[0]):
                written += remaining[0]
                break
            allowed = [token_id for rest in remaining
                       for token_id in self.vocab.prefix_tokens(rest)]
            best = pick_best(self.llm.next_logits(self.ids), allowed)
            self.ids.append(best)
            written += self.vocab.get_bytes(best) or b""
        return targets[written]

    def finish(self, rest: bytes) -> bool:
        """Write the rest ourselves when only one option is left.
        Args:
            rest: The bytes that are still missing.
        Returns:
            True if it worked, False if ``rest`` starts in the middle of
            a character (then the normal loop continues instead).
        """
        try:
            self.force(rest.decode("utf-8"))
        except UnicodeDecodeError:
            return False
        return True
