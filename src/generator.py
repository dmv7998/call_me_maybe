"""Generate text token by token, allowing only valid tokens."""

import json
import numpy as np
from pydantic import BaseModel
from src.constraints import (AFTER_BACKSLASH, CLOSED, IN_STRING, OPENING,
                             TokenTables, is_complete_number,
                             is_number_prefix)
from src.llm import LanguageModel
from src.models import FunctionCallResult, FunctionDefinition, ParamValue
from src.prompt import build_prompt
from src.vocab import Vocabulary

MAX_NUMBER_LENGTH = 20  # characters
EXTRA_STRING_TOKENS = 10  # a string may be this much longer than the request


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
        raise DecodingError("no valid token to choose from")
    scores = np.full(len(logits), -np.inf)
    scores[valid] = np.asarray(logits)[valid]
    return int(np.argmax(scores))


def parse_string(data: bytes) -> str:
    """Turn a written JSON string (with its quotes) into its value.
    Args:
        data: e.g. b'"a\\\\nb"'.
    Returns:
        The value, e.g. "a\\nb" with a real newline.
    """
    value: str = json.loads(data.decode("utf-8", errors="ignore"))
    return value


class Generator(BaseModel):
    """Builds the model's answer, one token at a time."""

    llm: LanguageModel
    vocab: Vocabulary
    tables: TokenTables
    ids: list[int] = []
    string_limit: int = 100  # max tokens per string value

    def write_call(self, functions: list[FunctionDefinition],
                   request: str) -> FunctionCallResult:
        """Turn one request into a function call.
        Args:
            functions: The functions the model may call.
            request: The user's natural-language request.
        Returns:
            The chosen function and its arguments.
        """
        self.string_limit = len(self.llm.encode(request)) + EXTRA_STRING_TOKENS
        self.force(build_prompt(functions, request))
        self.force('{"name": "')
        name = self.choose([function.name for function in functions],
                           end='"')
        function = next(f for f in functions if f.name == name)
        return FunctionCallResult(prompt=request, name=name,
                                  parameters=self.write_arguments(function))

    def write_arguments(
        self, function: FunctionDefinition
    ) -> dict[str, ParamValue]:
        """Write the "parameters" object, one value per parameter.
        The keys are forced; the model only writes the values. Each value
        ends with "," if another parameter follows, else with "}".
        Args:
            function: The chosen function.
        Returns:
            The argument values, by parameter name.
        """
        self.force(', "parameters": {')
        values: dict[str, ParamValue] = {}
        keys = list(function.parameters)
        for index, key in enumerate(keys):
            before = "" if index == 0 else " "
            end = "}" if index == len(keys) - 1 else ","
            values[key] = self.write_value(
                f"{before}{json.dumps(key)}:",
                function.parameters[key].type,
                end,
            )
        return values

    def write_value(self, key_text: str, kind: str, end: str) -> ParamValue:
        """Write a key (forced), then let the model write its value.
        Args:
            key_text: The key part, e.g. '"a":'.
            kind: The parameter type ("number", "string", ...).
            end: The character that must follow the value.
        Returns:
            The value as a Python object.
        """
        if kind == "string":
            self.force(key_text)
            return self.write_string(end)
        if kind == "boolean":
            self.force(key_text + " ")
            return self.choose(["true", "false"], end=end) == "true"
        self.force(key_text)
        return self.write_number(end, integer=kind == "integer")

    def write_number(self, end: str, integer: bool) -> float | int:
        """Let the model write a number, followed by ``end``.
        Args:
            end: The character that must follow the number.
            integer: True if no decimal point is allowed.
        Returns:
            The number (int for integers, float otherwise).
        """
        end_id = self.vocab.ids_by_bytes[end.encode("utf-8")]
        written = ""
        while len(written) < MAX_NUMBER_LENGTH:
            allowed = [token_id for token_id, text in self.tables.number_tokens
                       if is_number_prefix(written + text, integer)]
            if is_complete_number(written, integer):
                allowed.append(end_id)
            best = pick_best(self.llm.next_logits(self.ids), allowed)
            self.ids.append(best)
            if best == end_id:
                return int(written) if integer else float(written)
            written += self.vocab.text(best) or ""
        # Too long: finish the number ourselves.
        if not is_complete_number(written, integer):
            written += "0"
            self.force("0")
        self.force(end)
        return int(written) if integer else float(written)

    def write_string(self, end: str) -> str:
        """Let the model write a JSON string, then write ``end``.
        The model writes everything: the opening quote (with or without a
        space before it), the content and the closing quote. It may also
        close with the single token '",' or '"}' (quote + end).
        If the model writes a backslash and then a letter that JSON does
        not allow (like \\d in a regex), the missing second backslash is
        added, so \\d becomes \\\\d: valid JSON for the regex \\d.
        Args:
            end: The character that must follow the string.
        Returns:
            The string, with JSON escapes already decoded.
        """
        closers = set(self.tables.closers.get(end, []))
        state = OPENING
        written = b""
        steps = 0
        while state != CLOSED:
            if steps == self.string_limit:
                # Too long: close the string ourselves.
                closing = '\\"' if state == AFTER_BACKSLASH else '"'
                self.force(closing)
                written += closing.encode("utf-8")
                break
            moves = self.tables.string_moves[state]
            allowed = list(moves)
            if state == IN_STRING:
                allowed += closers
            if state == AFTER_BACKSLASH:
                allowed += list(self.tables.escape_repairs)
            best = pick_best(self.llm.next_logits(self.ids), allowed)
            data = self.vocab.get_bytes(best) or b""
            if state == IN_STRING and best in closers:
                self.ids.append(best)
                return parse_string(written + data[:-1])  # without end
            if state == OPENING:
                data = data.removeprefix(b" ")  # keep only '"...'
            if best in moves:
                state = moves[best]
            else:  # an escape repair
                self.force("\\")
                written += b"\\"
                state = self.tables.escape_repairs[best]
            self.ids.append(best)
            written += data
            steps += 1
        self.force(end)
        return parse_string(written)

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
