"""Input checks shared by the simulation models."""

import math
from numbers import Real


def require_number(name: str, value: object, *, allow_zero: bool = False) -> None:
    """Raise ValueError unless ``value`` is a finite number above zero.

    None, NaN and infinity are rejected, so a missing measurement can never slip
    into an equation and turn into a believable-looking time.
    """
    is_number = isinstance(value, Real) and not isinstance(value, bool)
    if is_number and math.isfinite(value) and (value > 0 or (allow_zero and value == 0)):
        return
    requirement = "zero or a positive number" if allow_zero else "a positive number"
    raise ValueError(f"{name} must be {requirement}, got {value!r}")
