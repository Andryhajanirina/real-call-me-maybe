"""Tests for JSON key and value context tracking."""

from call_me_maybe.json_context import JSONContext


def test_value_context() -> None:
    """Test value context."""
    context = JSONContext()

    context.start_value()
    for char in "a[eiou]":
        context.add_value_character(char)

    assert context.finish_value() == "a[eiou]"


def test_start_value_resets_previous_value() -> None:
    """Test start value resets previous value."""
    context = JSONContext()

    context.start_value()
    for char in "old":
        context.add_value_character(char)
    context.start_value()

    assert context.finish_value() == ""


def main() -> None:
    """Run this module as a diagnostic entry point."""
    test_value_context()
    test_start_value_resets_previous_value()


if __name__ == "__main__":
    main()
