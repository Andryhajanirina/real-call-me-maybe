"""Tests for incremental JSON syntax validation."""

from call_me_maybe.json_decoder import JSONDecoder
from call_me_maybe.json_state import JSONState


def test_nested_object() -> None:
    """Test nested object."""
    decoder = JSONDecoder()
    tokens = [
        "{",
        '"a"',
        ":",
        "265",
        ",",
        '"b"',
        ":",
        "345",
        "}",
    ]

    for token in tokens:
        result = decoder.consume_text(token)
        print(
            f"{token!r:20} -> {result} -> {decoder.state}"
        )
        print("    stack:", decoder.object_stack)


def test_json_with_spaces() -> None:
    """Test json with spaces."""
    decoder = JSONDecoder()
    tokens = [
        "{",
        '"a"',
        ":",
        " ",
        "265",
        ",",
        " ",
        '"b"',
        ":",
        " ",
        "345",
        " ",
        "}",
    ]

    for token in tokens:
        result = decoder.consume_text(token)
        print(
            f"{token!r:20} -> {result} -> {decoder.state}"
        )
        print("    stack:", decoder.object_stack)


def test_whitespace() -> None:
    """Test whitespace."""
    decoder = JSONDecoder()

    whitespace_chars = [" ", "\t", "\n", "\r"]

    for char in whitespace_chars:
        print(
            f"{char!r:5} -> "
            f"{decoder.is_whitespace(char)}"
            )


def test_invalid_number_with_space() -> None:
    """Test invalid number with space."""
    decoder = JSONDecoder()
    tokens = [
        "{",
        '"a"',
        ":",
        "26",
        " ",
        "5",
        "}",
    ]

    for token in tokens:
        result = decoder.consume_token(token)
        print(
            f"{token!r:20} -> {result} -> {decoder.state}"
        )
        print("    stack:", decoder.object_stack)


def test_partial_invalid_token() -> None:
    """Test partial invalid token."""
    decoder = JSONDecoder()
    tokens = [
        "{",
        '"a"',
        ":",
    ]

    for token in tokens:
        assert decoder.consume_token(token) is True

    print("Before invalid token:", decoder.state, decoder.object_stack)

    result = decoder.consume_token("26 5")

    print("Result:", result)
    print("After invalid token:", decoder.state, decoder.object_stack)


def test_after_done() -> None:
    """Test after done."""
    decoder = JSONDecoder()

    tokens = [
        "{",
        '"a"',
        ":",
        "265",
        "}",
    ]

    for token in tokens:
        assert decoder.consume_text(token) is True

    print("State after valid JSON:", decoder.state)

    result = decoder.consume_token(" ")
    print("Token after DONE:", result)
    print("State after attempt:", decoder.state)


def test_spaces_after_string() -> None:
    """Test spaces after string."""
    decoder = JSONDecoder()
    tokens = [
        "{",
        '"name"',
        ":",
        '"andry"',
        " ",
        "}",
    ]

    for token in tokens:
        result = decoder.consume_token(token)
        print(
            f"{token!r:20} -> {result} -> {decoder.state}"
        )
        print("    stack:", decoder.object_stack)


def test_multi_character_token() -> None:
    """Test multi character token."""
    decoder = JSONDecoder()

    tokens = [
        "{",
        '"a"',
        ":",
        "345",
        " }",
    ]

    for token in tokens:
        result = decoder.consume_token(token)
        print(
            f"{token!r:20} -> {result} -> {decoder.state}"
        )
        print("    stack:", decoder.object_stack)


def test_number_followed_by_space() -> None:
    """Test number followed by space."""
    decoder = JSONDecoder()

    tokens = [
        "{",
        '"a"',
        ":",
        "345",
        " ",
        "}",
    ]

    for token in tokens:
        result = decoder.consume_token(token)
        print(
            f"{token!r:20} -> {result} -> {decoder.state}"
        )


def test_number_followed_by_comma() -> None:
    """Test number followed by comma."""
    decoder = JSONDecoder()

    tokens = [
        "{",
        '"a"',
        ":",
        "345",
        " ",
        ",",
        '"b"',
        ":",
        "10",
        "}",
    ]

    for token in tokens:
        result = decoder.consume_token(token)
        print(
            f"{token!r:20} -> {result} -> {decoder.state}"
        )


def test_invalid_number_space_digit() -> None:
    """Test invalid number space digit."""
    decoder = JSONDecoder()

    tokens = [
        "{",
        '"a"',
        ":",
        "345",
        " ",
        "6",
    ]

    for token in tokens:
        result = decoder.consume_token(token)
        print(
            f"{token!r:20} -> {result} -> {decoder.state}"
        )


def test_escaped_quotes() -> None:
    """Test escaped quotes."""
    decoder = JSONDecoder()

    tokens = [
        "{",
        '"name"',
        ":",
        '"John \\"The Boss\\" Smith"',
        "}",
    ]

    for token in tokens:
        assert decoder.consume_text(token) is True


def test_escaped_backslashes() -> None:
    """Test escaped backslashes."""
    decoder = JSONDecoder()

    tokens = [
        "{",
        '"path"',
        ":",
        '"C:\\\\Users\\\\Andry\\\\Documents"',
        "}",
    ]

    for token in tokens:
        assert decoder.consume_text(token) is True


def test_unicode_escape() -> None:
    """Test unicode escape."""
    decoder = JSONDecoder()

    tokens = [
        "{",
        '"name"',
        ":",
        '"Caf\\u00e9"',
        "}",
    ]

    for token in tokens:
        assert decoder.consume_text(token) is True


def test_invalid_escape_character() -> None:
    """Test invalid escape character."""
    decoder = JSONDecoder()

    assert decoder.consume_text('{"name":"John') is True
    assert decoder.consume_text('\\q') is False


def test_invalid_unicode_escape() -> None:
    """Test invalid unicode escape."""
    decoder = JSONDecoder()

    assert decoder.consume_text('{"name":"Caf') is True
    assert decoder.consume_text('\\u12G4') is False


def test_incomplete_unicode_escape() -> None:
    """Test incomplete unicode escape."""
    decoder = JSONDecoder()

    assert decoder.consume_text('{"name":"Caf') is True
    assert decoder.consume_text('\\u12') is True
    assert decoder.consume_text('"}') is False


def main() -> None:
    """Run this module as a diagnostic entry point."""
    tokens = [
        '{', '"a"', ':', '0',
        ',', '"b"', ':', '5',
        '}'
    ]

    decoder = JSONDecoder()

    for token in tokens:
        result = decoder.consume_token(token)
        print(
            repr(token),
            "->",
            result,
            "->",
            decoder.state,
            "stack:",
            decoder.object_stack,
        )


if __name__ == "__main__":
    main()


def test_whitespace_after_opening_object() -> None:
    """Test that JSON whitespace is accepted after an opening brace."""
    decoder = JSONDecoder()
    assert decoder.consume_text("{ ") is True
    assert decoder.consume_text('"name": "Ada"}') is True
    assert decoder.state == JSONState.DONE


def test_unescaped_control_characters_are_rejected() -> None:
    """Test that raw control characters are invalid inside JSON strings."""
    decoder = JSONDecoder()
    assert decoder.consume_text('{"name":"Ada') is True
    assert decoder.consume_text("\n") is False
