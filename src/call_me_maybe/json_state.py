"""States used by the incremental JSON syntax decoder."""

from enum import Enum, auto


class JSONState(Enum):
    """Represent the parser state after consuming a JSON character."""

    START = auto()
    EXPECT_KEY_OR_END = auto()
    EXPECT_KEY_START = auto()
    KEY_CONTENT = auto()
    EXPECT_COLON = auto()
    EXPECT_VALUE_START = auto()
    VALUE_CONTENT = auto()
    EXPECT_NUMBER_DIGIT = auto()
    EXPECT_ZERO_END = auto()
    EXPECT_FRACTION_DIGIT = auto()
    EXPECT_EXPONENT = auto()
    EXPECT_EXPONENT_DIGIT = auto()
    EXPECT_EXPONENT_NUMBER = auto()
    VALUE_NUMBER = auto()
    EXPECT_COMMA = auto()
    EXPECT_OBJECT_END = auto()
    DONE = auto()
