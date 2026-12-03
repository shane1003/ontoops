from typing import Annotated

from pydantic import BeforeValidator


def blank_to_none(value: object) -> object:
    """Swaps NUL, which PostgreSQL text rejects, for a space, strips, and turns "" into None."""
    if isinstance(value, str):
        return value.replace("\x00", " ").strip() or None
    return value


# A model answer's text, stripped; an empty answer fails a Text and becomes None in a TextOrNone.
# The validator wraps the whole union, since inside one branch its None would not reach the other.
type Text = Annotated[str, BeforeValidator(blank_to_none)]
type TextOrNone = Annotated[str | None, BeforeValidator(blank_to_none)]
