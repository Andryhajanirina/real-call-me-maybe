"""Incrementally validate JSON syntax while model tokens are generated."""

from .json_state import JSONState


class JSONDecoder:
    """Validate JSON one character at a time.

    The decoder supports JSON objects, strings, and numbers. It deliberately
    exposes intermediate states so token constraints can decide which
    vocabulary entries are legal at each generation step.
    """

    def __init__(self) -> None:
        """Create a decoder positioned before the first JSON character."""
        self.state = JSONState.START
        self.object_stack: list[str] = []
        self.escape_next = False
        self.unicode_escape_remaining = 0

    def consume_char(self, char: str) -> bool:
        """Consume one character and validate it."""
        if len(char) != 1:
            raise ValueError("consume_char expects exactly one character.")

        if self.state == JSONState.DONE:
            return self.is_whitespace(char)

        if self.state == JSONState.START:
            if self.is_whitespace(char):
                return True
            if char == "{":
                self.object_stack.append("object")
                self.state = JSONState.EXPECT_KEY_OR_END
                return True

        elif self.state == JSONState.EXPECT_KEY_OR_END:
            if self.is_whitespace(char):
                return True
            if char == '"':
                self.state = JSONState.KEY_CONTENT
                return True
            if char == "}":
                if not self.object_stack:
                    return False
                self.object_stack.pop()
                self.state = (
                    JSONState.DONE
                    if not self.object_stack
                    else JSONState.EXPECT_COMMA
                )
                return True

        elif self.state == JSONState.EXPECT_KEY_START:
            if self.is_whitespace(char):
                return True
            if char == '"':
                self.state = JSONState.KEY_CONTENT
                return True

        elif self.state == JSONState.KEY_CONTENT:
            return self._consume_string_character(char, JSONState.EXPECT_COLON)

        elif self.state == JSONState.EXPECT_COLON:
            if self.is_whitespace(char):
                return True
            if char == ":":
                self.state = JSONState.EXPECT_VALUE_START
                return True

        elif self.state == JSONState.EXPECT_VALUE_START:
            if self.is_whitespace(char):
                return True
            if char == '"':
                self.state = JSONState.VALUE_CONTENT
                return True
            if char == "{":
                self.object_stack.append("object")
                self.state = JSONState.EXPECT_KEY_OR_END
                return True
            if char == "-":
                self.state = JSONState.EXPECT_NUMBER_DIGIT
                return True
            if char == "0":
                self.state = JSONState.EXPECT_ZERO_END
                return True
            if char in "123456789":
                self.state = JSONState.VALUE_NUMBER
                return True

        elif self.state == JSONState.VALUE_CONTENT:
            return self._consume_string_character(char, JSONState.EXPECT_COMMA)

        elif self.state == JSONState.EXPECT_NUMBER_DIGIT:
            if char == "0":
                self.state = JSONState.EXPECT_ZERO_END
                return True
            if char in "123456789":
                self.state = JSONState.VALUE_NUMBER
                return True

        elif self.state == JSONState.EXPECT_ZERO_END:
            if self.is_whitespace(char):
                self.state = JSONState.EXPECT_COMMA
                return True
            if char == ".":
                self.state = JSONState.EXPECT_FRACTION_DIGIT
                return True
            if char in "eE":
                self.state = JSONState.EXPECT_EXPONENT
                return True
            if char in ",}":
                return self._consume_object_terminator(char)

        elif self.state == JSONState.VALUE_NUMBER:
            if char in "0123456789":
                return True
            if char == ".":
                self.state = JSONState.EXPECT_FRACTION_DIGIT
                return True
            if char in "eE":
                self.state = JSONState.EXPECT_EXPONENT
                return True
            if self.is_whitespace(char):
                self.state = JSONState.EXPECT_COMMA
                return True
            if char in ",}":
                return self._consume_object_terminator(char)

        elif self.state == JSONState.EXPECT_FRACTION_DIGIT:
            if char in "0123456789":
                self.state = JSONState.VALUE_NUMBER
                return True

        elif self.state == JSONState.EXPECT_EXPONENT:
            if char in "+-":
                self.state = JSONState.EXPECT_EXPONENT_DIGIT
                return True
            if char in "0123456789":
                self.state = JSONState.EXPECT_EXPONENT_NUMBER
                return True

        elif self.state == JSONState.EXPECT_EXPONENT_DIGIT:
            if char in "0123456789":
                self.state = JSONState.EXPECT_EXPONENT_NUMBER
                return True

        elif self.state == JSONState.EXPECT_EXPONENT_NUMBER:
            if char in "0123456789":
                return True
            if self.is_whitespace(char):
                self.state = JSONState.EXPECT_COMMA
                return True
            if char in ",}":
                return self._consume_object_terminator(char)

        elif self.state == JSONState.EXPECT_COMMA:
            if self.is_whitespace(char):
                return True
            if char == ",":
                self.state = JSONState.EXPECT_KEY_START
                return True
            if char == "}":
                if not self.object_stack:
                    return False
                self.object_stack.pop()
                self.state = (
                    JSONState.DONE
                    if not self.object_stack
                    else JSONState.EXPECT_COMMA
                )
                return True

        return False

    def _consume_string_character(
        self,
        char: str,
        closing_state: JSONState,
    ) -> bool:
        """Consume a character inside a JSON string."""
        if self.unicode_escape_remaining > 0:
            if char not in "0123456789abcdefABCDEF":
                return False
            self.unicode_escape_remaining -= 1
            return True

        if self.escape_next:
            self.escape_next = False
            if char == "u":
                self.unicode_escape_remaining = 4
                return True
            return char in '"\\/bfnrt'

        if char == "\\":
            self.escape_next = True
            return True
        if char == '"':
            self.state = closing_state
            return True
        return ord(char) >= 0x20

    def _consume_object_terminator(self, char: str) -> bool:
        """Close a number and consume its object-level delimiter."""
        if char == ",":
            self.state = JSONState.EXPECT_KEY_START
            return True
        if char == "}":
            if not self.object_stack:
                return False
            self.object_stack.pop()
            self.state = (
                JSONState.DONE
                if not self.object_stack
                else JSONState.EXPECT_COMMA
            )
            return True
        return False

    def consume_text(self, text: str) -> bool:
        """Consume text atomically, restoring the state if it is invalid."""
        snapshot = self._snapshot()
        for char in text:
            if not self.consume_char(char):
                self._restore(snapshot)
                return False
        return True

    def consume_token(self, token: str) -> bool:
        """Consume a token only if it does not end inside an escape."""
        snapshot = self._snapshot()
        if not self.consume_text(token):
            return False
        if self.escape_next or self.unicode_escape_remaining:
            self._restore(snapshot)
            return False
        return True

    def is_token_valid(self, token: str) -> bool:
        """Check a token without changing the current decoder state."""
        snapshot = self._snapshot()
        try:
            return self.consume_text(token)
        finally:
            self._restore(snapshot)

    def _snapshot(self) -> tuple[JSONState, list[str], bool, int]:
        """Return a copy of all mutable parser state."""
        return (
            self.state,
            self.object_stack.copy(),
            self.escape_next,
            self.unicode_escape_remaining,
        )

    def _restore(
        self,
        snapshot: tuple[JSONState, list[str], bool, int],
    ) -> None:
        """Restore a previously captured parser state."""
        (
            self.state,
            self.object_stack,
            self.escape_next,
            self.unicode_escape_remaining,
        ) = snapshot

    @staticmethod
    def is_whitespace(char: str) -> bool:
        """Return whether ``char`` is JSON whitespace."""
        return char in (" ", "\\t", "\\n", "\\r")
