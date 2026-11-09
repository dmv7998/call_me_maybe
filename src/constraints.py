"""Rules that decide which tokens are allowed for each kind of value.
The tables are built once at start-up, so that each decoding step only
looks at tokens that can be valid instead of all ~150k tokens.
"""

import re
from pydantic import BaseModel
from src.vocab import Vocabulary

# A number may start with one space: models write " -2" with the token " -".
NUMBER_PREFIX = re.compile(r" ?-?(\d+(\.\d*)?)?")
NUMBER_COMPLETE = re.compile(r" ?-?\d+(\.\d+)?")
INTEGER_PREFIX = re.compile(r" ?-?\d*")
INTEGER_COMPLETE = re.compile(r" ?-?\d+")

# States while writing a JSON string.
OPENING = 0          # before the opening quote
IN_STRING = 1        # normal text
AFTER_BACKSLASH = 2  # the next character must complete an escape (\n, \")
CLOSED = 3           # the closing quote was written
ESCAPABLE = b'"\\/bfnrt'
END_CHARS = ",}"  # what can follow a value inside the JSON object


def is_number_prefix(text: str, integer: bool) -> bool:
    """Check that text can still grow into a valid number.
    Args:
        text: What has been written so far, e.g. " -", "12", "12.".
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
    """Follow the bytes of one token through a JSON string.
    Args:
        state: OPENING, IN_STRING or AFTER_BACKSLASH.
        data: The token's bytes.
    Returns:
        The state after the token, CLOSED if its last byte is the
        closing quote, or None if the token is not allowed here.
    """
    if state == OPENING:
        # The first token must open the string: '"' or ' "', possibly
        # followed by content, e.g. ' "*' or '"hello'.
        if data.startswith(b' "'):
            data = data[2:]
        elif data.startswith(b'"'):
            data = data[1:]
        else:
            return None
        state = IN_STRING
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
        number_tokens: (id, text) of every token made only of
            space 0-9 . -
        string_moves: For each string state (OPENING, IN_STRING,
            AFTER_BACKSLASH), a dict {token id: state after the token}
            of all allowed tokens.
        escape_repairs: Tokens that are not a valid escape after a
            backslash, but become valid if one more backslash is put
            before them (the model meant a regex escape like \\d).
        closers: For "," and "}", the tokens that close a string and
            then write that character, e.g. '",' or ']",' for ",".
    """

    number_tokens: list[tuple[int, str]]
    string_moves: dict[int, dict[int, int]]
    escape_repairs: dict[int, int]
    closers: dict[str, list[int]]


def build_tables(vocab: Vocabulary) -> TokenTables:
    """Sort all tokens once, at start-up.
    Args:
        vocab: The model's vocabulary.
    Returns:
        The tables used during decoding.
    """
    number_tokens = []
    moves: dict[int, dict[int, int]] = {
        OPENING: {}, IN_STRING: {}, AFTER_BACKSLASH: {}
    }
    repairs: dict[int, int] = {}
    closers: dict[str, list[int]] = {end: [] for end in END_CHARS}
    for token_id, data in enumerate(vocab.tokens):
        if not data:
            continue
        if all(byte in b" 0123456789.-" for byte in data):
            number_tokens.append((token_id, data.decode("ascii")))
        for state, table in moves.items():
            after = walk_string(state, data)
            if after is not None:
                table[token_id] = after
        if token_id not in moves[AFTER_BACKSLASH]:
            repaired = walk_string(AFTER_BACKSLASH, b"\\" + data)
            if repaired is not None:
                repairs[token_id] = repaired

        last = data[-1:].decode("ascii", errors="ignore")
        if last in closers and walk_string(IN_STRING, data[:-1]) == CLOSED:
            closers[last].append(token_id)
    return TokenTables(number_tokens=number_tokens, string_moves=moves,
                       escape_repairs=repairs, closers=closers)
