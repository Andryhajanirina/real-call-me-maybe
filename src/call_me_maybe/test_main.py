"""Tests for constrained function and argument generation."""

from typing import Any, cast
from llm_sdk import Small_LLM_Model
from call_me_maybe.main import generate_string_parameter
from call_me_maybe.json_decoder import JSONDecoder
from call_me_maybe.json_state import JSONState


class FakeModel:
    """Simulate model logits for a predefined token sequence."""

    def __init__(self, token_ids: list[int]) -> None:
        """Initialize the instance."""
        self.token_ids = token_ids
        self.position = 0

    def get_logits_from_input_ids(
        self,
        input_ids: list[int],
    ) -> list[float]:
        """Implement the get logits from input ids operation."""
        vocab_size = 151643
        logits = [-100.0] * vocab_size

        if self.position >= len(self.token_ids):
            raise ValueError("Unexpected model inference")

        token_id = self.token_ids[self.position]
        logits[token_id] = 100.0
        self.position += 1

        return logits


def test_tokenizer_merges_string_closing_quote_and_comma(
    constraints: Any,
) -> None:
    """Test tokenizer merges string closing quote and comma."""
    token_ids = constraints.tokenizer.encode('",')

    token_texts = [
        constraints.get_token_text(token_id)
        for token_id in token_ids
    ]

    assert token_texts == ['",']

    decoder = JSONDecoder()
    decoder.consume_text('{"parameters":{"name":"Andry"')

    assert decoder.state == JSONState.EXPECT_COMMA

    assert not decoder.consume_text('",')


def test_generate_string_parameter(
    constraints: Any,
) -> None:
    """Test generate string parameter."""
    token_ids = (
        constraints.tokenizer.encode('"')
        + constraints.tokenizer.encode("Andry")
        + constraints.tokenizer.encode('"')
        + constraints.tokenizer.encode(",")
    )

    fake_model = FakeModel(token_ids)

    result = generate_string_parameter(
        cast(Small_LLM_Model, fake_model),
        "Say hello to Andry",
        "fn_greet",
        "name",
        constraints,
    )

    assert result == "Andry"
    assert fake_model.position == len(token_ids)


def test_generate_string_parameter_multiple_words(
    constraints: Any,
) -> None:
    """Test generate string parameter multiple words."""
    expected = "John Smith"
    token_ids = (
        constraints.tokenizer.encode('"')
        + constraints.tokenizer.encode(expected)
        + constraints.tokenizer.encode('"')
        + constraints.tokenizer.encode(",")
    )

    fake_model = FakeModel(token_ids)

    result = generate_string_parameter(
        cast(Small_LLM_Model, fake_model),
        "Greet John Smith",
        "fn_greet",
        "name",
        constraints,
    )

    assert result == expected
    assert fake_model.position == len(token_ids)


def test_generate_string_parameter_with_comma(
    constraints: Any,
) -> None:
    """Test generate string parameter with comma."""
    expected = "hello, world!"
    token_ids = (
        constraints.tokenizer.encode('"')
        + constraints.tokenizer.encode(expected)
        + constraints.tokenizer.encode('"')
        + constraints.tokenizer.encode(",")
    )

    fake_model = FakeModel(token_ids)

    result = generate_string_parameter(
        cast(Small_LLM_Model, fake_model),
        "Reverse the string hello, world!",
        "fn_reverse_string",
        "s",
        constraints,
    )

    assert result == expected
    assert fake_model.position == len(token_ids)


def test_generate_string_parameter_with_escaped_quote(
    constraints: Any,
) -> None:
    """Test generate string parameter with escaped quote."""
    expected = 'John "The Boss" Smith'
    token_ids = (
        constraints.tokenizer.encode('"')
        + constraints.tokenizer.encode('John \\"The Boss\\" Smith')
        + constraints.tokenizer.encode('"')
        + constraints.tokenizer.encode(",")
    )

    fake_model = FakeModel(token_ids)

    result = generate_string_parameter(
        cast(Small_LLM_Model, fake_model),
        'Greet John "The Boss" Smith',
        "fn_greet",
        "name",
        constraints,
    )

    assert result == expected
    assert fake_model.position == len(token_ids)


def test_generate_string_parameter_with_backslash(
    constraints: Any,
) -> None:
    """Test generate string parameter with backslash."""
    expected = r"C:\Users\Andry\Documents"
    token_ids = (
        constraints.tokenizer.encode('"')
        + constraints.tokenizer.encode(r"C:\\Users\\Andry\\Documents")
        + constraints.tokenizer.encode('"')
        + constraints.tokenizer.encode(",")
    )

    fake_model = FakeModel(token_ids)

    result = generate_string_parameter(
        cast(Small_LLM_Model, fake_model),
        "Return the Windows path C:\\Users\\Andry\\Documents",
        "fn_reverse_string",
        "s",
        constraints,
    )

    assert result == expected
    assert fake_model.position == len(token_ids)


def test_generate_string_parameter_with_unicode_escape(
    constraints: Any,
) -> None:
    """Test generate string parameter with unicode escape."""
    expected = "Café"

    token_ids = (
        constraints.tokenizer.encode('"')
        + constraints.tokenizer.encode("Caf\\u00e9")
        + constraints.tokenizer.encode('"')
        + constraints.tokenizer.encode(",")
    )

    fake_model = FakeModel(token_ids)

    result = generate_string_parameter(
        cast(Small_LLM_Model, fake_model),
        "Return the word Café",
        "fn_reverse_string",
        "s",
        constraints,
    )

    assert result == expected
    assert fake_model.position == len(token_ids)


def test_extract_numeric_values_preserves_order_and_sign() -> None:
    """Test extract numeric values preserves order and sign."""
    from call_me_maybe.main import extract_numeric_values

    assert extract_numeric_values("Add -2 and -3") == ["-2", "-3"]
    assert extract_numeric_values("Multiply 26.5 by 34.5") == [
        "26.5",
        "34.5",
    ]


def test_extract_numeric_values_normalizes_json_number_syntax() -> None:
    """Test extract numeric values normalizes json number syntax."""
    from call_me_maybe.main import extract_numeric_values

    assert extract_numeric_values("Use +.5 and 4.") == ["0.5", "4.0"]


def test_extract_numeric_values_does_not_parse_number_words() -> None:
    """Test extract numeric values does not parse number words."""
    from call_me_maybe.main import extract_numeric_values

    assert extract_numeric_values("Add ten and two") == []


def test_extract_numeric_arguments_separates_conjoined_cardinals() -> None:
    """Treat independent number words joined by 'and' as separate values."""
    from call_me_maybe.main import extract_numeric_arguments

    assert extract_numeric_arguments("What is the sum of ten and two?") == [
        "10",
        "2",
    ]


def test_extract_numeric_arguments_parses_compound_cardinals() -> None:
    """Keep number words joined by a scale word in one numeric value."""
    from call_me_maybe.main import extract_numeric_arguments

    assert extract_numeric_arguments(
        "Add one hundred and twenty five to twenty-one."
    ) == ["125", "21"]


def test_extract_numeric_arguments_preserves_mixed_value_order() -> None:
    """Preserve source order when digits and number words are mixed."""
    from call_me_maybe.main import extract_numeric_arguments

    assert extract_numeric_arguments("Add 3, ten, and 2.") == [
        "3",
        "10",
        "2.0",
    ]


def test_regex_normalization_for_digit_replacement() -> None:
    """Test regex normalization for digit replacement."""
    from call_me_maybe.main import normalize_regex_parameter

    result = normalize_regex_parameter(
        r"[0-9]+",
        "Replace all numbers in the source text with NUMBERS.",
    )

    assert result == r"/[0-9]+/g"


def test_repeated_regex_alternative_can_be_closed_early() -> None:
    """Detect a model repeating an identical regex alternative."""

    from call_me_maybe.main import extract_repeated_regex_alternative

    assert (
        extract_repeated_regex_alternative(
            r"[0-9]+(?=\\d+)|[0-9]+(?=\\d+)|"
        )
        == r"[0-9]+(?=\d+)"
    )
    assert extract_repeated_regex_alternative("[0-9]+|[a-z]+") is None


def test_regex_normalization_removes_unmatched_lookahead() -> None:
    """Prefer a simpler pattern when it matches more source text."""

    from call_me_maybe.main import normalize_regex_parameter

    result = normalize_regex_parameter(
        r"[0-9]+(?=\s*\d+)",
        'Replace all numbers in "Hello 34 I\'m 233 years old" with NUMBERS.',
    )

    assert result == r"/[0-9]+/g"


def test_repeated_word_pattern_can_be_closed_early() -> None:
    """Recognize a complete repeated word pattern before generation loops."""

    from call_me_maybe.main import extract_repeated_word_target

    assert (
        extract_repeated_word_target(
            "cat.*cat.*cat",
            "Substitute the word 'cat' with 'dog'.",
        )
        == "cat"
    )
    assert (
        extract_repeated_word_target(
            "cat.*cat",
            "Match the full sequence in the source text.",
        )
        is None
    )


def test_regex_normalization_collapses_repeated_word_matches() -> None:
    """Collapse repeated wildcard-separated copies of one requested word."""

    from call_me_maybe.main import normalize_regex_parameter

    result = normalize_regex_parameter(
        "cat.*cat.*cat",
        "Substitute the word 'cat' with 'dog' in 'The cat sat on the mat'.",
    )

    assert result == "/cat/gi"


def test_regex_normalization_for_vowel_replacement() -> None:
    """Test regex normalization for vowel replacement."""
    from call_me_maybe.main import normalize_regex_parameter

    result = normalize_regex_parameter(
        "[aeiou]",
        "Replace all vowels in the source text with asterisks.",
    )

    assert result == "/[aeiouy]/gi"


def test_regex_normalization_for_multiple_word_matches() -> None:
    """Test regex normalization for multiple word matches."""
    from call_me_maybe.main import normalize_regex_parameter

    result = normalize_regex_parameter(
        "cat",
        "Substitute cat with dog in the source text.",
    )

    assert result == "/cat/gi"


def test_extract_explicit_replacement_with_uppercase_value() -> None:
    """Test extraction of an explicitly stated uppercase replacement."""
    from call_me_maybe.main import extract_explicit_replacement

    assert (
        extract_explicit_replacement(
            "Replace all numbers in the source text with NUMBERS."
        )
        == "NUMBERS"
    )


def test_extract_explicit_replacement_with_quoted_value() -> None:
    """Test extraction of a quoted replacement value."""
    from call_me_maybe.main import extract_explicit_replacement

    assert (
        extract_explicit_replacement(
            "Replace every occurrence of cat with 'dog'."
        )
        == "dog"
    )


def test_extract_explicit_replacement_without_explicit_value() -> None:
    """Test that no replacement is extracted when none is explicit."""
    from call_me_maybe.main import extract_explicit_replacement

    assert (
        extract_explicit_replacement(
            "Replace all vowels in the source text."
        )
        is None
    )


class CharacterTokenizer:
    """Provide a one-character-per-token tokenizer for numeric unit tests."""

    def encode(self, text: str) -> list[int]:
        """Encode each character using its Unicode code point."""
        return [ord(char) for char in text]

    def decode(self, token_ids: list[int]) -> str:
        """Decode character token IDs back into text."""
        return "".join(chr(token_id) for token_id in token_ids)


class NumericConstraints:
    """Provide the minimal constraint interface used by numeric generation."""

    def __init__(self) -> None:
        """Initialize the decoder and test tokenizer."""
        from call_me_maybe.json_context import JSONContext

        self.tokenizer = CharacterTokenizer()
        self.decoder = JSONDecoder()
        self.context = JSONContext()
        self.current_function: str | None = None
        self.current_parameter: str | None = None
        self.current_key = ""
        self.reading_parameters = False

    def reset(self) -> None:
        """Reset the JSON decoder and parameter context."""
        from call_me_maybe.json_context import JSONContext

        self.decoder = JSONDecoder()
        self.context = JSONContext()
        self.current_function = None
        self.current_parameter = None
        self.current_key = ""
        self.reading_parameters = False

    def process_token(
        self, token_id: int, generated_tokens: list[int]
    ) -> None:
        """Consume one character and track the parameter key."""
        from call_me_maybe.json_state import JSONState

        char = self.get_token_text(token_id)
        previous_state = self.decoder.state
        if not self.decoder.consume_char(char):
            raise ValueError(f"Invalid test token: {char!r}")

        if previous_state in (
            JSONState.EXPECT_KEY_OR_END,
            JSONState.EXPECT_KEY_START,
        ) and char == '"':
            self.context.start_key()
        elif previous_state == JSONState.KEY_CONTENT:
            if char == '"':
                self.current_key = self.context.finish_key()
                if self.current_key == "parameters":
                    self.reading_parameters = True
                elif self.reading_parameters:
                    self.current_parameter = self.current_key
            else:
                self.context.add_key_character(char)

    def get_token_text(self, token_id: int) -> str:
        """Return the text represented by a character token ID."""
        return self.tokenizer.decode([token_id])

    def get_tokens_by_text(self, text: str) -> set[int]:
        """Return the token ID for the requested delimiter."""
        return {ord(text)} if len(text) == 1 else set()

    def is_compact_token_valid(self, token_id: int) -> bool:
        """Check whether a character token preserves JSON syntax."""
        return self.decoder.is_token_valid(self.get_token_text(token_id))

    def get_current_parameter_type(self) -> str:
        """Return the numeric type used by this focused test."""
        return "number"

    def get_allowed_value_tokens(self) -> set[int]:
        """Return numeric characters for the unconstrained fallback path."""
        return {ord(char) for char in "-0123456789.eE"}


class FlatLogitModel:
    """Return equal logits so token constraints choose each token."""

    def get_logits_from_input_ids(self, input_ids: list[int]) -> list[float]:
        """Return a fixed-size vector of equal logits."""
        return [0.0] * 256


def test_numeric_generation_follows_explicit_candidate_tokens() -> None:
    """Test that explicit numeric values are emitted without alteration."""
    from call_me_maybe.main import generate_number_parameter

    constraints = NumericConstraints()
    result = generate_number_parameter(
        cast(Small_LLM_Model, FlatLogitModel()),
        "Multiply -3.25 by 8.",
        "fn_multiply",
        "a",
        cast(Any, constraints),
        expected_value="-3.25",
    )

    assert result == "-3.25"
    assert constraints.decoder.state == JSONState.EXPECT_KEY_START


def test_save_results_writes_an_atomic_json_array(tmp_path: Any) -> None:
    """Test that completed function calls are written as valid JSON."""
    import json
    from pathlib import Path

    from call_me_maybe.main import save_results
    from call_me_maybe.models import FunctionCallResult

    output_path = Path(tmp_path) / "nested" / "results.json"
    result = FunctionCallResult(
        prompt="Add 2 and 3",
        name="fn_add_numbers",
        parameters={"a": 2.0, "b": 3.0},
    )

    save_results([result], output_path)

    saved = json.loads(output_path.read_text(encoding="utf-8"))
    assert saved == [result.model_dump()]
    assert not output_path.with_name(".results.json.tmp").exists()


def test_identify_function_uses_dynamic_token_limit(
    constraints: Any,
) -> None:
    """Select a function without requiring a hard-coded token limit."""
    from call_me_maybe.main import identify_function

    function_name, token_ids = max(
        constraints.encoded_function_names.items(),
        key=lambda item: len(item[1]),
    )
    fake_model = FakeModel(token_ids)

    result = identify_function(
        cast(Small_LLM_Model, fake_model),
        "Select the available function.",
        constraints,
        "Available functions",
    )

    assert result == function_name
    assert fake_model.position == len(token_ids)


def test_extract_explicit_replacement_resolves_unicode_symbol_names() -> None:
    """Resolve a named replacement symbol through Unicode character names."""
    from call_me_maybe.main import extract_explicit_replacement

    assert (
        extract_explicit_replacement(
            "Replace all vowels in the source text with asterisks."
        )
        == "*"
    )


def test_generate_parameters_normalizes_regex_at_orchestration_boundary(
    monkeypatch: Any,
) -> None:
    """Normalize regex strings before storing generated parameters."""
    from types import SimpleNamespace

    import call_me_maybe.main as main_module

    parameter = SimpleNamespace(description="Regular expression to match.")
    function_definition = SimpleNamespace(
        description="Replace vowels in a string.",
        parameters={"regex": parameter},
    )

    class FakeSchema:
        """Provide the function metadata needed by parameter orchestration."""

        def get_function(self, function_name: str) -> Any:
            assert function_name == "fn_replace"
            return function_definition

    def generate_raw_regex(*args: Any, **kwargs: Any) -> str:
        return "/[aeiou]/gi"

    monkeypatch.setattr(
        main_module,
        "generate_string_parameter",
        generate_raw_regex,
    )

    result = main_module.generate_parameters(
        cast(Small_LLM_Model, object()),
        "Replace all vowels in 'Programming is fun' with asterisks.",
        "fn_replace",
        [("regex", "string")],
        cast(Any, object()),
        cast(Any, FakeSchema()),
    )

    assert result["regex"] == "/[aeiouy]/gi"



def test_colorize_json_applies_terminal_colors() -> None:
    """Color JSON keys, string values, numbers, and punctuation."""
    from call_me_maybe.main import TERMINAL_COLORS, colorize_json

    result = colorize_json(
        '{"prompt":"Hello","parameters":{"count":2,"active":true}}'
    )

    assert f"{TERMINAL_COLORS['cyan']}\"prompt\"" in result
    assert f"{TERMINAL_COLORS['green']}\"Hello\"" in result
    assert f"{TERMINAL_COLORS['yellow']}2" in result
    assert f"{TERMINAL_COLORS['magenta']}true" in result
    assert TERMINAL_COLORS["reset"] in result
