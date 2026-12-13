"""Checksum algorithms that tell real-looking numbers apart from random digit strings."""


def digits_only(s: str) -> str:
    return "".join(ch for ch in s if ch.isdigit())


def luhn_valid(number: str) -> bool:
    """Luhn check, used by payment cards.

    From the right, double every second digit (subtract 9 if it goes above 9) and add everything up.
    The total must be divisible by 10.
    """
    digits = [int(d) for d in digits_only(number)]
    if len(digits) < 2:
        return False
    total = 0
    for i, d in enumerate(reversed(digits)):
        if i % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


# Verhoeff tables: multiplication (D), permutation (P) in the dihedral group D5.
_D = [
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9], [1, 2, 3, 4, 0, 6, 7, 8, 9, 5],
    [2, 3, 4, 0, 1, 7, 8, 9, 5, 6], [3, 4, 0, 1, 2, 8, 9, 5, 6, 7],
    [4, 0, 1, 2, 3, 9, 5, 6, 7, 8], [5, 9, 8, 7, 6, 0, 4, 3, 2, 1],
    [6, 5, 9, 8, 7, 1, 0, 4, 3, 2], [7, 6, 5, 9, 8, 2, 1, 0, 4, 3],
    [8, 7, 6, 5, 9, 3, 2, 1, 0, 4], [9, 8, 7, 6, 5, 4, 3, 2, 1, 0],
]
_P = [
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9], [1, 5, 7, 6, 2, 8, 3, 0, 9, 4],
    [5, 8, 0, 3, 7, 9, 6, 1, 4, 2], [8, 9, 1, 6, 0, 4, 3, 5, 2, 7],
    [9, 4, 5, 3, 1, 2, 8, 7, 6, 0], [4, 2, 8, 6, 5, 7, 3, 9, 0, 1],
    [2, 7, 9, 3, 8, 0, 6, 4, 1, 5], [7, 0, 4, 6, 9, 1, 3, 2, 5, 8],
]


def verhoeff_valid(number: str) -> bool:
    """Verhoeff check, used by Aadhaar. Catches every single-digit typo and every swap of neighbours."""
    digits = digits_only(number)
    if not digits:
        return False
    c = 0
    for i, ch in enumerate(reversed(digits)):
        c = _D[c][_P[i % 8][int(ch)]]
    return c == 0


# ---------- making valid fake numbers (for test data and, later, format-keeping stand-ins) ----------

_INV = [0, 4, 3, 2, 1, 5, 6, 7, 8, 9]   # Verhoeff inverse table


def verhoeff_check_digit(payload: str) -> str:
    """The digit to append to `payload` so the whole number passes verhoeff_valid."""
    c = 0
    for i, ch in enumerate(reversed(digits_only(payload))):
        c = _D[c][_P[(i + 1) % 8][int(ch)]]    # i + 1: the check digit will take position 0
    return str(_INV[c])


def luhn_check_digit(payload: str) -> str:
    """The digit to append to `payload` so the whole number passes luhn_valid."""
    total = 0
    for i, d in enumerate(reversed([int(x) for x in digits_only(payload)])):
        if i % 2 == 0:                          # these get doubled once the check digit is added
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return str((10 - total % 10) % 10)
