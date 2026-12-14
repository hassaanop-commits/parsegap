import pytest

from parsegap.extractors import (
    after_last_marker,
    answer_is_first,
    answer_is_last,
    boxed,
    committed,
    distinct_letters,
    first_letter,
    has_self_correction,
    last_letter,
    option_text,
    snap,
    strict,
)

L = tuple("ABCD")
OPTS = ["Venus", "Mercury", "Mars", "Earth"]


def test_strict_requires_full_line():
    assert strict("Reasoning...\nAnswer: B", L) == "B"
    assert strict("Answer: B because it is closest", L) is None
    assert strict("**Answer: B**", L) is None


def test_answer_is_first_vs_last_on_self_correction():
    r = "The answer is A. Wait, actually the answer is C."
    assert answer_is_first(r, L) == "A"
    assert answer_is_last(r, L) == "C"


def test_marker_does_not_read_article_as_label():
    assert answer_is_last("The answer is a bit subtle, but overall B.", L) is None
    assert answer_is_last("answer: b.", L) == "B"
    assert answer_is_last("Final answer: (d)", L) == "D"


def test_marker_variants():
    assert answer_is_last("**Answer: C**", L) == "C"
    assert answer_is_last("so I'll go with D.", L) == "D"
    assert answer_is_last("The correct answer is (B) Mercury.", L) == "B"


def test_first_letter_reads_article():
    r = "A careful reading shows the answer.\nAnswer: C"
    assert first_letter(r, L) == "A"
    assert last_letter(r, L) == "C"


def test_last_letter_misreads_trailing_mention():
    r = "C) Mars\nThis is the textbook answer; D is a common mistake."
    assert last_letter(r, L) == "D"
    assert committed(r, L, ["Venus", "Mercury", "Mars", "Earth"]) == "C"


def test_after_last_marker_ignores_reasoning_letters():
    r = "Option A is wrong. Option B is right.\nAnswer: B"
    assert after_last_marker(r, L) == "B"
    assert after_last_marker("Option B fits.", L) is None


def test_boxed_variants():
    assert boxed(r"$\boxed{C}$", L) == "C"
    assert boxed(r"\boxed{\text{D}}", L) == "D"
    assert boxed(r"first \boxed{A} then \boxed{(B)}", L) == "B"
    assert boxed("no box here", L) is None


def test_option_text_prefers_last_and_longest():
    assert option_text("Not Venus. It is Mercury.", L, OPTS) == "B"
    assert option_text("anything", L, None) is None
    nums = ["0", "32", "100", "212"]
    assert option_text("the answer is 32.", L, nums) == "B"
    assert option_text("in 1832 it was known", L, nums) is None


def test_committed_handles_hedge_then_commit():
    r = "It is either B or C. B is tempting, but C is more precise, so I'll go with C."
    assert committed(r, L) == "C"


def test_committed_refuses_to_guess():
    r = "Both B (Mercury) and C (Mars) seem defensible; the question is ambiguous."
    assert committed(r, L, OPTS) is None


def test_committed_bare_final_line_and_option_text():
    assert committed("Some thoughts.\n(B)", L) == "B"
    assert committed("Considering each choice carefully, the correct one is Mars.", L, OPTS) == "C"
    assert committed("I think A good answer needs more context.", L) is None


def test_committed_single_letter_skips_articles():
    assert committed("A quick check: option D is the only valid one", L) == "D"


def test_snap_always_returns_a_label():
    assert snap("Mercury is closest", L, OPTS) == "B"
    assert snap("no idea", L, None) in L


def test_helpers():
    assert has_self_correction("Wait, actually no")
    assert not has_self_correction("Straightforward.")
    assert distinct_letters("A careful look: B, then C, then B.", L) == ["B", "C"]


@pytest.mark.parametrize("fn", [answer_is_first, answer_is_last, first_letter, last_letter])
def test_extended_labels(fn):
    labels = tuple("ABCDEFGHIJ")
    assert fn("Answer: H", labels) == "H"
