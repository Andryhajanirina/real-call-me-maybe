"""Track the current JSON key and string value during token decoding."""


class JSONContext:
    """Store the text of the key or string value currently being decoded."""

    def __init__(self) -> None:
        """Initialize empty key and value buffers."""
        self.current_key = ""
        self.current_value = ""

    def start_key(self) -> None:
        """Start collecting a new object key."""
        self.current_key = ""

    def add_key_character(self, char: str) -> None:
        """Append one decoded character to the current key."""
        self.current_key += char

    def finish_key(self) -> str:
        """Return the key collected so far."""
        return self.current_key

    def start_value(self) -> None:
        """Start collecting a new string value."""
        self.current_value = ""

    def add_value_character(self, char: str) -> None:
        """Append one decoded character to the current string value."""
        self.current_value += char

    def finish_value(self) -> str:
        """Return the string value collected so far."""
        return self.current_value

    def is_key(self, key: str) -> bool:
        """Return whether the current key equals ``key``."""
        return self.current_key == key

    def is_function_name_key(self) -> bool:
        """Return whether the current key is the top-level function name."""
        return self.current_key == "name"
