"""Rules that decide which tokens are allowed for each kind of value.
The tables are built once at start-up, so that each decoding step only
looks at tokens that can be valid instead of all ~150k tokens.
"""
import re
from pydantic import BaseModel
from src.vocab import Vocabulary

NUMBER_PREFIX = re.compile(r"-?(\d+(\.\d*)?)?")
NUMBER_COMPLETE = re.compile(r"-?\d+(\.\d+)?")
INTEGER_PREFIX = re.compile(r"-?\d*")
INTEGER_COMPLETE = re.compile(r"-?\d+")

# States while writing the inside of a JSON string.
IN_STRING = 0      # normal text
AFTER_BACKSLASH = 1  # the next character must complete an escape (\n, \")
CLOSED = 2         # the closing quote was written
ESCAPABLE = b'"\\/bfnrt'


def is_number_prefix(text: str, integer: bool) -> bool:
    """Check that text can still grow into a valid number.
    Args:
        text: What has been written so far, e.g. "-", "12", "12.".
        integer: True if no decimal point is allowed.
    Returns:
        True if text is the beginning of a valid number.
    """
    pattern = INTEGER_PREFIX if integer else NUMBER_PREFIX
    return pattern.fullmatch(text) is not None


def is_complete_number(text: str, integer: bool) -> bool:
    """Check that text is a finished number, e.g. "12" or "-3.5".
    Args:
        text: What has been written so far.
        integer: True if no decimal point is allowed.
    Returns:
        True if the number may end here.
    """
    pattern = INTEGER_COMPLETE if integer else NUMBER_COMPLETE
    return pattern.fullmatch(text) is not None


def walk_string(state: int, data: bytes) -> int | None:
    """Follow the bytes of one token inside a JSON string.
    Args:
        state: IN_STRING or AFTER_BACKSLASH.
        data: The token's bytes.
    Returns:
        The state after the token, CLOSED if its last byte is the
        closing quote, or None if the token is not allowed here.
    """
    for index, byte in enumerate(data):
        if state == AFTER_BACKSLASH:
            if byte not in ESCAPABLE:
                return None
            state = IN_STRING
        elif byte == ord("\\"):
            state = AFTER_BACKSLASH
        elif byte == ord('"'):
            return CLOSED if index == len(data) - 1 else None
        elif byte < 0x20:
            return None
    return state


class TokenTables(BaseModel):
    """Pre-sorted tokens for numbers and strings.
    Attributes:
        number_tokens: (id, text) of every token made only of 0-9 . -
        string_moves: For IN_STRING and AFTER_BACKSLASH, a dict
            {token id: state after the token} of all allowed tokens.
    """

    number_tokens: list[tuple[int, str]]
    string_moves: list[dict[int, int]]


def build_tables(vocab: Vocabulary) -> TokenTables:
    """Sort all tokens once, at start-up.
    Args:
        vocab: The model's vocabulary.
    Returns:
        The tables used during decoding.
    """
    number_tokens = []
    moves: list[dict[int, int]] = [{}, {}]
    for token_id, data in enumerate(vocab.tokens):
        if not data:
            continue
        if all(byte in b"0123456789.-" for byte in data):
            number_tokens.append((token_id, data.decode("ascii")))
        for state in (IN_STRING, AFTER_BACKSLASH):
            after = walk_string(state, data)
            if after is not None:
                moves[state][token_id] = after
    return TokenTables(number_tokens=number_tokens, string_moves=moves)
