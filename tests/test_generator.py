"""Tests for src/generator.py with a fake model (no real LLM needed)."""

import pytest

from src.generator import DecodingError, Generator, pick_best
from src.llm import LanguageModel
from src.vocab import Vocabulary

TOKENS = [b"fn_", b"fn", b"f", b"n", b"_", b"add", b"greet", b'"',
          b"hello", b"a", b"d", b"g", b"r", b"e", b"t"]
EXTRA_IDS = 5  # like the real model: more logits than vocab entries


def token_id(data: bytes) -> int:
    """Return the id of a token in TOKENS."""
    return TOKENS.index(data)


class FakeModel(LanguageModel):
    """A model that always gives the same scores, set by the test."""

    scores: dict[int, float] = {}
    calls: int = 0

    def encode(self, text: str) -> list[int]:
        return [0]

    def next_logits(self, ids: list[int]) -> list[float]:
        self.calls += 1
        size = len(TOKENS) + EXTRA_IDS
        return [self.scores.get(i, 0.0) for i in range(size)]


def make_generator(scores: dict[int, float]) -> Generator:
    """Build a Generator with the fake model and the small vocabulary."""
    model = FakeModel(sdk=None, scores=scores)
    return Generator(llm=model, vocab=Vocabulary(tokens=list(TOKENS)))


def test_pick_best_ignores_forbidden_tokens() -> None:
    logits = [9.0, 1.0, 5.0, 3.0]
    assert pick_best(logits, [1, 3]) == 3


def test_pick_best_without_valid_token() -> None:
    with pytest.raises(DecodingError):
        pick_best([1.0, 2.0], [7])


def test_prefix_tokens() -> None:
    vocab = Vocabulary(tokens=list(TOKENS))
    found = vocab.prefix_tokens(b"fn_add")
    assert sorted(found) == sorted([token_id(b"f"), token_id(b"fn"),
                                    token_id(b"fn_")])


def test_model_preference_decides() -> None:
    generator = make_generator({token_id(b"fn_"): 5.0,
                                token_id(b"greet"): 5.0})
    assert generator.choose(["fn_add", "fn_greet"], end='"') == "fn_greet"


def test_model_cannot_escape() -> None:
    scores = {token_id(b"hello"): 100.0}
    scores.update({len(TOKENS) + i: 1000.0 for i in range(EXTRA_IDS)})
    generator = make_generator(scores)
    assert generator.choose(["fn_add", "fn_greet"], end='"') in (
        "fn_add", "fn_greet")


def test_prefix_option_needs_end() -> None:
    generator = make_generator({token_id(b"fn"): 5.0, token_id(b"_"): 5.0,
                                token_id(b"add"): 5.0})
    assert generator.choose(["fn", "fn_add"], end='"') == "fn_add"


def test_single_option_skips_the_model() -> None:
    generator = make_generator({})
    assert generator.choose(["fn_greet"], end='"') == "fn_greet"
    assert isinstance(generator.llm, FakeModel)
    assert generator.llm.calls == 0
