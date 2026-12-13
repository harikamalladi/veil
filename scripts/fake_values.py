"""Print pools of valid-looking FAKE values for drafting test documents.

Aadhaar numbers pass Verhoeff; card numbers are the payment networks' published test numbers
(they pass Luhn but can never be charged). The seed is fixed, so the output is always the same.

Usage: uv run python scripts/fake_values.py [--n 20]
"""

import argparse
import random
import string

from veil.rules.checksums import luhn_valid, verhoeff_check_digit, verhoeff_valid

# Published test card numbers (Visa, Mastercard, Amex, Discover, Diners, JCB).
TEST_CARDS = [
    "4111111111111111", "4012888888881881", "4242424242424242", "4000056655665556",
    "5555555555554444", "5105105105105100", "5200828282828210", "378282246310005",
    "371449635398431", "6011111111111117", "6011000990139424", "30569309025904",
    "3530111333300000",
]
PAN_HOLDER = "PPPPPCFHT"   # mostly individuals (P), some companies (C), firms (F), HUFs (H), trusts (T)


def aadhaar(rng: random.Random) -> str:
    payload = rng.choice("23456789") + "".join(rng.choice(string.digits) for _ in range(10))
    number = payload + verhoeff_check_digit(payload)
    assert verhoeff_valid(number)
    return f"{number[:4]} {number[4:8]} {number[8:]}"


def pan(rng: random.Random) -> str:
    letters = string.ascii_uppercase
    return ("".join(rng.choice(letters) for _ in range(3)) + rng.choice(PAN_HOLDER)
            + rng.choice(letters) + "".join(rng.choice(string.digits) for _ in range(4)) + rng.choice(letters))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20)
    args = ap.parse_args()
    rng = random.Random(2026)
    for card in TEST_CARDS:
        assert luhn_valid(card), card

    print("AADHAAR:", ", ".join(aadhaar(rng) for _ in range(args.n)))
    print("PAN:    ", ", ".join(pan(rng) for _ in range(args.n)))
    print("CARDS:  ", ", ".join(TEST_CARDS))
    print("PHONE (IN):", ", ".join(f"+91 9{rng.randint(1000, 9999)} {rng.randint(10000, 99999)}" for _ in range(args.n)))
    print("IP (docs ranges):", ", ".join(f"{rng.choice(['192.0.2', '198.51.100', '203.0.113'])}.{rng.randint(1, 254)}"
                                         for _ in range(10)))


if __name__ == "__main__":
    main()
