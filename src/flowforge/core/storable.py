"""Detection of parsed JSON values that PostgreSQL jsonb cannot store."""

import math
from typing import Any

UNSTORABLE_TEXT = "text contains a null character or an invalid Unicode character"
UNSTORABLE_NUMBER = "number is not finite or is too large"


def find_unstorable_value(value: Any, *, check_numbers: bool = True) -> str | None:
    """
    Return the reason a parsed JSON value cannot be stored, or None if it can.

    Checks dictionary keys as well as values. The reason never includes the offending
    text, because a lone surrogate would also break encoding of the error response.
    Iterative, so deeply nested input cannot exhaust the Python stack.
    """
    pending = [value]
    while pending:
        current = pending.pop()
        if isinstance(current, str):
            if any(char == "\x00" or "\ud800" <= char <= "\udfff" for char in current):
                return UNSTORABLE_TEXT
        elif isinstance(current, float):
            if check_numbers and not math.isfinite(current):
                return UNSTORABLE_NUMBER
        elif isinstance(current, dict):
            pending.extend(current.keys())
            pending.extend(current.values())
        elif isinstance(current, list):
            pending.extend(current)
    return None
