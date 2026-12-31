from lmwrapper.prompt_trimming import (
    CharPromptTrimmer,
    GenericTokenTrimmer,
    TrimmingTokenizer,
)


def test_char_simple():
    trimmer = CharPromptTrimmer(3)
    result = trimmer.trim_text("abcdefghijklmnopqrstuvwxyz")
    assert result == "xyz"


def test_trim_segmented():
    trimmer = CharPromptTrimmer(7)
    result = trimmer.trim_text(["abc", "def", "ghi"])
    assert result == "defghi"


def test_trim_lines():
    trimmer = CharPromptTrimmer(10)
    result = trimmer.trim_text_line_level("abc\ndef\nghib\nabc")
    assert result == "ghib\nabc"


class _CharTokenizer(TrimmingTokenizer):
    def tokenize(self, text: str) -> list[str]:
        return list(text)


def test_generic_token_trimmer_sides():
    text = "abcdefghij"
    left = GenericTokenTrimmer(3, _CharTokenizer(), start_from_left_side=True)
    right = GenericTokenTrimmer(3, _CharTokenizer(), start_from_left_side=False)
    assert left.trim_text(text) == "abc"
    assert right.trim_text(text) == "hij"
    assert right.trim_text("ab") == "ab"
    assert GenericTokenTrimmer(0, _CharTokenizer(), False).trim_text(text) == ""
