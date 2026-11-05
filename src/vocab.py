"""Map every token id to the exact bytes it produces.

``vocab.json`` maps token strings to ids, e.g. ``{"Ġsum": 2629}``.
The strings are not plain text: byte-level BPE replaces every byte with
a printable character, so a space is stored as ``Ġ`` and a newline as
``Ċ``. This module reverses that replacement.
"""

from pydantic import BaseModel, NonNegativeInt, TypeAdapter, ValidationError
from src.loader import InputError, describe_error, read_json
from typing import Any


def byte_to_char_table() -> dict[int, str]:
    """Build the GPT-2 byte -> character table used by byte-level BPE.
    Printable bytes keep their own character. The other bytes (space,
    newline, control bytes, ...) get characters from 256 upward, in
    order: byte 10 (newline) -> 'Ċ' (266), byte 32 (space) -> 'Ġ' (288).
    Returns:
        A dict with one printable character for each of the 256 bytes.
    """
    printable = [
        *range(ord("!"), ord("~") + 1),
        *range(ord("¡"), ord("¬") + 1),
        *range(ord("®"), ord("ÿ") + 1),
    ]
    table = {byte: chr(byte) for byte in printable}
    shift = 0
    for byte in range(256):
        if byte not in table:
            table[byte] = chr(256 + shift)
            shift += 1
    return table


CHAR_TO_BYTE = {char: byte for byte, char in byte_to_char_table().items()}


def token_to_bytes(token: str) -> bytes | None:
    """Convert a token string from vocab.json to the bytes it stands for.

    Args:
        token: A token as written in vocab.json, e.g. "Ġsum".

    Returns:
        The real bytes, e.g. b" sum", or None if the token contains a
        character that is not in the byte table.
    """
    try:
        return bytes(CHAR_TO_BYTE[char] for char in token)
    except KeyError:
        return None


class Vocabulary(BaseModel):
    """Bytes of every token, indexed by token id.
    ``tokens[i]`` is None when id ``i`` has no entry in vocab.json
    (special tokens such as ``<|im_end|>`` live in another file).
    """

    tokens: list[bytes | None]
    ids_by_bytes: dict[bytes, int] = {}

    def model_post_init(self, context: Any, /) -> None:
        """Build the reverse table (bytes -> id) after creation.
        Args:
            context: Unused, required by pydantic.
        """
        self.ids_by_bytes = {
            data: token_id
            for token_id, data in enumerate(self.tokens)
            if data is not None
        }

    def prefix_tokens(self, data: bytes) -> list[int]:
        """Find every token that is a beginning of ``data``.
        Example: for b'greet"' this returns the ids of b"g", b"gr",
        b"greet", ... (only the ones that exist in the vocabulary).
        Args:
            data: The text that still has to be written.
        Returns:
            The ids of all matching tokens.
        """
        found = []
        for end in range(1, len(data) + 1):
            token_id = self.ids_by_bytes.get(data[:end])
            if token_id is not None:
                found.append(token_id)
        return found

    @property
    def size(self) -> int:
        """Number of token ids covered (highest id + 1)."""
        return len(self.tokens)

    def get_bytes(self, token_id: int) -> bytes | None:
        """Return the bytes of a token, or None if the id is unknown.
        Args:
            token_id: The id to look up.
        Returns:
            The token's bytes, or None.
        """
        if 0 <= token_id < len(self.tokens):
            return self.tokens[token_id]
        return None

    def text(self, token_id: int) -> str | None:
        """Return a token as text.
        Args:
            token_id: The id to look up.
        Returns:
            The decoded text, or None if the id is unknown or the token
            holds only part of a multi-byte character (e.g. half of 'é').
        """
        data = self.get_bytes(token_id)
        if data is None:
            return None
        try:
            return data.decode("utf-8")
        except UnicodeDecodeError:
            return None


def load_vocabulary(path: str) -> Vocabulary:
    """Read vocab.json and build the id -> bytes table.
    Args:
        path: Path of the vocab.json file.
    Returns:
        The vocabulary.
    Raises:
        InputError: If the file is missing, invalid or empty.
    """
    data = read_json(path)
    try:
        mapping = TypeAdapter(
            dict[str, NonNegativeInt]
        ).validate_python(data)
    except ValidationError as err:
        raise InputError(
            f"bad vocabulary file '{path}': {describe_error(err)}"
        ) from None
    if not mapping:
        raise InputError(f"vocabulary file '{path}' is empty")

    tokens: list[bytes | None] = [None] * (max(mapping.values()) + 1)
    for token, token_id in mapping.items():
        tokens[token_id] = token_to_bytes(token)
    return Vocabulary(tokens=tokens)


def main() -> None:
    """Self-check on the real model: compare our decoding with the SDK's.
    Run with ``uv run python -m src.vocab``. Downloads the model the
    first time.
    """
    from llm_sdk import Small_LLM_Model

    model = Small_LLM_Model()
    vocab = load_vocabulary(str(model.get_path_to_vocab_file()))
    known = [i for i in range(vocab.size) if vocab.tokens[i] is not None]
    partial = [i for i in known if vocab.text(i) is None]
    print(f"ids: {vocab.size}, known: {len(known)}, partial: {len(partial)}")

    prompt = "What is the sum of 2 and 3?"
    ids: list[int] = model.encode(prompt).tolist()[0]
    print(f"\n{prompt!r} -> {ids}")
    for token_id in ids:
        print(f"  {token_id:>7} -> {vocab.text(token_id)!r}")

    mismatches = 0
    for token_id in known:
        text = vocab.text(token_id)
        if text is not None and text != str(model.decode([token_id])):
            mismatches += 1
            if mismatches <= 5:
                print(f"  mismatch {token_id}: {text!r}")
    print(f"\nchecked {len(known) - len(partial)} tokens, "
          f"{mismatches} mismatches")
    logits = model.get_logits_from_input_ids(ids)
    print(f"logits per step: {len(logits)} (vocab ids: {vocab.size})")


if __name__ == "__main__":
    main()
