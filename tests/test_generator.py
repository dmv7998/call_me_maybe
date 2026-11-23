"""Tests for src/generator.py with a fake model (no real LLM needed)."""

import pytest

from src.constraints import build_tables
from src.generator import DecodingError, Generator, pick_best
from src.llm import LanguageModel
from src.models import FunctionDefinition, ParameterSpec
from src.vocab import Vocabulary

TOKENS = [b"fn_", b"fn", b"f", b"n", b"_", b"add", b"greet", b'"',
          b"hello", b"a", b"d", b"g", b"r", b"e", b"t",
          b"1", b"2", b".", b"-", b",", b"}", b"\\", b"hi", b'hi"',
          b'"x', b"\n", b'",', b'"}', b"true", b"false", b" -", b" ",
          b"tr", b"ue", b"fa", b"lse", b' "', b' "*', b']",']
EXTRA_IDS = 5  # like the real model: more logits than vocab entries


def tid(data: bytes) -> int:
    """Return the id of a token in TOKENS."""
    return TOKENS.index(data)


class FakeModel(LanguageModel):
    """A model whose scores follow a script: one dict per call."""

    script: list[dict[int, float]] = []
    calls: int = 0

    def encode(self, text: str) -> list[int]:
        return [0]

    def next_logits(self, ids: list[int]) -> list[float]:
        scores = self.script[min(self.calls, len(self.script) - 1)]
        self.calls += 1
        size = len(TOKENS) + EXTRA_IDS
        return [scores.get(i, 0.0) for i in range(size)]


def make_generator(*script: dict[int, float]) -> Generator:
    """Build a Generator with the fake model and the small vocabulary."""
    vocab = Vocabulary(tokens=list(TOKENS))
    return Generator(llm=FakeModel(sdk=None, script=list(script) or [{}]),
                     vocab=vocab, tables=build_tables(vocab))


# --- pick_best and choose ------------------------------------------------

def test_pick_best_ignores_forbidden_tokens() -> None:
    assert pick_best([9.0, 1.0, 5.0, 3.0], [1, 3]) == 3


def test_pick_best_without_valid_token() -> None:
    with pytest.raises(DecodingError):
        pick_best([1.0, 2.0], [7])


def test_prefix_tokens() -> None:
    vocab = Vocabulary(tokens=list(TOKENS))
    found = vocab.prefix_tokens(b"fn_add")
    assert sorted(found) == sorted([tid(b"f"), tid(b"fn"), tid(b"fn_")])


def test_model_preference_decides() -> None:
    generator = make_generator({tid(b"fn_"): 5.0, tid(b"greet"): 5.0})
    assert generator.choose(["fn_add", "fn_greet"], end='"') == "fn_greet"


def test_model_cannot_escape() -> None:
    scores = {tid(b"hello"): 100.0}
    scores.update({len(TOKENS) + i: 1000.0 for i in range(EXTRA_IDS)})
    generator = make_generator(scores)
    assert generator.choose(["fn_add", "fn_greet"], end='"') in (
        "fn_add", "fn_greet")


def test_prefix_option_needs_end() -> None:
    generator = make_generator({tid(b"fn"): 5.0, tid(b"_"): 5.0,
                                tid(b"add"): 5.0})
    assert generator.choose(["fn", "fn_add"], end='"') == "fn_add"


def test_single_option_skips_the_model() -> None:
    generator = make_generator()
    assert generator.choose(["fn_greet"], end='"') == "fn_greet"
    assert isinstance(generator.llm, FakeModel)
    assert generator.llm.calls == 0


# --- numbers -------------------------------------------------------------

def test_number() -> None:
    generator = make_generator({tid(b"-"): 5.0}, {tid(b"1"): 5.0},
                               {tid(b"."): 5.0}, {tid(b"2"): 5.0},
                               {tid(b","): 5.0})
    assert generator.write_number(",", integer=False) == -1.2


def test_number_with_leading_space() -> None:
    generator = make_generator({tid(b" -"): 5.0}, {tid(b"2"): 5.0},
                               {tid(b"}"): 5.0})
    assert generator.write_number("}", integer=False) == -2.0


def test_number_cannot_end_too_early() -> None:
    # The model wants "," first and after "1.", but a number is needed.
    generator = make_generator({tid(b","): 9.0, tid(b"1"): 1.0},
                               {tid(b"."): 9.0},
                               {tid(b","): 9.0, tid(b"2"): 1.0},
                               {tid(b","): 9.0})
    assert generator.write_number(",", integer=False) == 1.2


def test_integer_has_no_decimal_point() -> None:
    generator = make_generator({tid(b"2"): 1.0, tid(b"."): 9.0},
                               {tid(b"}"): 5.0, tid(b"."): 9.0})
    value = generator.write_number("}", integer=True)
    assert value == 2 and isinstance(value, int)


def test_number_too_long_is_cut() -> None:
    generator = make_generator({tid(b"1"): 5.0})
    assert generator.write_number(",", integer=True) == int("1" * 20)


# --- strings and booleans -------------------------------------------------

OPEN = {tid(b' "'): 5.0}  # scores for the opening quote


def test_string() -> None:
    generator = make_generator(OPEN, {tid(b'hi"'): 5.0})
    assert generator.write_string(",") == "hi"


def test_string_must_open_with_quote() -> None:
    generator = make_generator({tid(b"hi"): 9.0, tid(b' "'): 1.0},
                               {tid(b'"'): 5.0})
    assert generator.write_string(",") == ""
    assert generator.ids[0] == tid(b' "')


def test_string_opening_with_content() -> None:
    # ' "*' opens the string and writes "*" in one token.
    generator = make_generator({tid(b' "*'): 5.0}, {tid(b'"'): 5.0})
    assert generator.write_string(",") == "*"


def test_string_closed_with_end() -> None:
    # '",' closes the string and writes the end in one token.
    generator = make_generator(OPEN, {tid(b"hi"): 5.0}, {tid(b'",'): 5.0})
    assert generator.write_string(",") == "hi"
    assert generator.ids[-1] == tid(b'",')


def test_string_closed_with_content_and_end() -> None:
    # ']",' writes "]", closes the string and writes the end.
    generator = make_generator(OPEN, {tid(b"hi"): 5.0}, {tid(b']",'): 5.0})
    assert generator.write_string(",") == "hi]"
    assert generator.ids[-1] == tid(b']",')


def test_comma_token_can_open() -> None:
    # As the FIRST token, '",' is an opening quote followed by ",".
    generator = make_generator({tid(b'",'): 9.0}, {tid(b'"'): 5.0})
    assert generator.write_string(",") == ","


def test_string_wrong_closer_is_blocked() -> None:
    # '"}' would close the object, but a "," is needed here.
    generator = make_generator(OPEN, {tid(b"hi"): 5.0},
                               {tid(b'"}'): 9.0, tid(b'"'): 5.0})
    assert generator.write_string(",") == "hi"
    assert tid(b'"}') not in generator.ids


def test_string_escape() -> None:
    generator = make_generator(OPEN, {tid(b"\\"): 5.0}, {tid(b"n"): 5.0},
                               {tid(b'"'): 5.0})
    assert generator.write_string("}") == "\n"


def test_string_escape_repair() -> None:
    # The model writes \d (invalid JSON): a second backslash is added.
    generator = make_generator(OPEN, {tid(b"\\"): 5.0}, {tid(b"d"): 5.0},
                               {tid(b'"'): 5.0})
    assert generator.write_string("}") == "\\d"


def test_string_blocks_bad_tokens() -> None:
    # A raw newline and a quote in the middle are forbidden.
    generator = make_generator(
        OPEN,
        {tid(b"\n"): 9.0, tid(b'"x'): 9.0, tid(b"hi"): 5.0},
        {tid(b'"'): 5.0},
    )
    assert generator.write_string(",") == "hi"


def test_string_too_long_is_closed() -> None:
    generator = make_generator(OPEN, {tid(b"hi"): 5.0})
    generator.string_limit = 5
    assert generator.write_string(",") == "hi" * 4


def test_boolean() -> None:
    generator = make_generator({tid(b"fa"): 5.0, tid(b"lse"): 5.0})
    assert generator.write_value('"ok":', "boolean", "}") is False


def test_write_arguments() -> None:
    function = FunctionDefinition(
        name="fn_greet", parameters={"name": ParameterSpec(type="string")}
    )
    generator = make_generator(OPEN, {tid(b'hi"'): 5.0})
    assert generator.write_arguments(function) == {"name": "hi"}
