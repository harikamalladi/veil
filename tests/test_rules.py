"""Rule detector tests. All values are fake (test card numbers, made-up IDs)."""

import pytest

from veil.rules import detect
from veil.rules.checksums import luhn_valid, verhoeff_valid


def found(text):
    return [(text[s.start:s.end], s.label) for s in detect(text)]


# ---------- checksums ----------

def test_luhn():
    assert luhn_valid("4111 1111 1111 1111")      # standard Visa test number
    assert not luhn_valid("4111 1111 1111 1112")  # last digit changed


def test_verhoeff():
    assert verhoeff_valid("2345 6789 0124")
    assert not verhoeff_valid("2345 6789 0125")   # last digit changed
    assert not verhoeff_valid("2345 6789 0142")   # two digits swapped


# ---------- should be found ----------

@pytest.mark.parametrize("text, expected", [
    ("Aadhaar: 2345 6789 0124.", ("2345 6789 0124", "AADHAAR")),
    ("aadhaar no 234567890124", ("234567890124", "AADHAAR")),
    ("PAN ABCPE1234F attached", ("ABCPE1234F", "PAN")),
    ("Card 4111-1111-1111-1111 expires soon", ("4111-1111-1111-1111", "CARD_NUMBER")),
    ("amex 378282246310005", ("378282246310005", "CARD_NUMBER")),
    ("Pay to ananya.iyer@okaxis today", ("ananya.iyer@okaxis", "UPI_ID")),
    ("My UPI is ravi99@kestrelbank", ("ravi99@kestrelbank", "UPI_ID")),
    ("Write to ravi.k@example.co.in", ("ravi.k@example.co.in", "EMAIL")),
    ("Call +91 98765 43210 now", ("+91 98765 43210", "PHONE")),
    ("call 9876543210", ("9876543210", "PHONE")),
    ("US office (415) 555-0132", ("(415) 555-0132", "PHONE")),
    ("server at 203.0.113.42 is down", ("203.0.113.42", "IP_ADDRESS")),
    ("ipv6 2001:db8::8a2e:370:7334 ok", ("2001:db8::8a2e:370:7334", "IP_ADDRESS")),
    ("key AIzaSyFAKE00000000000000000000000000000 here", ("AIzaSyFAKE00000000000000000000000000000", "API_KEY")),
    ("aws AKIAFAKE0000EXAMPLE1 leaked", ("AKIAFAKE0000EXAMPLE1", "API_KEY")),
    ("token ghp_FAKEfakeFAKEfakeFAKEfakeFAKEfake0000 ok", ("ghp_FAKEfakeFAKEfakeFAKEfakeFAKEfake0000", "API_KEY")),
    ('OPENAI_API_KEY = "sk-proj-FAKE0000fake0000FAKE0000"', ("sk-proj-FAKE0000fake0000FAKE0000", "API_KEY")),
    ('db_secret: "Zx81mQpLr0Wt2vYa"', ("Zx81mQpLr0Wt2vYa", "API_KEY")),
    ("password: Monsoon@2024", ("Monsoon@2024", "PASSWORD")),
    ("password: hunter", ("hunter", "PASSWORD")),        # after ':' any word counts
    ("new password Tr1cky!x", ("Tr1cky!x", "PASSWORD")),
    ("with the password K9@jL2mZt$W4.", ("K9@jL2mZt$W4", "PASSWORD")),  # full stop not included
    ("Your OTP is 556677.", ("556677", "PASSWORD")),
    ("Passport No. K1234567", ("K1234567", "PASSPORT")),
    ("Account number: 50100234567812", ("50100234567812", "BANK_ACCOUNT")),
    ("Date of birth: 12/04/1994", ("12/04/1994", "DOB")),
    ("She was born on 3rd March 1991.", ("3rd March 1991", "DOB")),
])
def test_detects(text, expected):
    assert expected in found(text)


# ---------- should NOT be found (look-alikes) ----------

@pytest.mark.parametrize("text", [
    "Aadhaar: 2345 6789 0125",              # fails Verhoeff
    "Aadhaar: 1234 5678 9012",              # Aadhaar never starts with 0 or 1
    "Card 4111 1111 1111 1112",             # fails Luhn
    "Order ABCDE1234F shipped",             # 4th letter E is not a valid PAN holder type
    "meet me @ 5pm",                         # not a UPI ID
    "ping me on alice@slack",               # unknown handle, no UPI context
    "version 1.2.3.400 released",           # 400 is not a valid IPv4 octet
    "meeting at 10:30:45",                   # time, not IPv6
    "Invoice K1234567 paid",                # passport-like, but no 'passport' nearby
    "Order id 50100234567812",              # account-like, but no 'account' nearby
    "Meeting on 12/04/2024",                # an ordinary date, not a DOB
    "Total is 4111111",                      # too short for anything
    "Ref 578239014025 noted",               # passes Verhoeff by chance, but plain digits need Aadhaar context
    "Code 3789-23615487",                    # odd grouping is not an Aadhaar
    "Your password must be changed",         # 'must' is not a password
    "A password is required",               # 'required' is not a password
    "Bank routing number: 047101259",       # routing numbers are not sensitive (D-007)
    "**Temporary Password Notification**",  # a heading, not a password
    "url?grant_type=password&scope=openid", # URL parameter, not a password
])
def test_ignores_lookalikes(text):
    assert found(text) == []


# ---------- overlaps ----------

def test_card_is_not_also_reported_as_aadhaar():
    # The last 12 digits of this card must not be picked up as a separate Aadhaar.
    text = "Card 4111 1111 1111 1111"
    assert found(text) == [("4111 1111 1111 1111", "CARD_NUMBER")]


def test_email_is_not_also_a_upi_id():
    assert found("mail ravi@okaxis.com") == [("ravi@okaxis.com", "EMAIL")]


def test_password_label_covers_only_the_value():
    text = "Login password is hunter22 thanks"
    assert found(text) == [("hunter22", "PASSWORD")]


def test_api_key_is_never_partially_matched():
    # A partial match would leave the tail of the key unmasked (a leak).
    text = "key AIzaSyFAKE0000000000000000000000000000000 here"
    spans = found(text)
    assert spans == [("AIzaSyFAKE0000000000000000000000000000000", "API_KEY")]


# ---------- check-digit generators ----------

def test_check_digit_generators_match_validators():
    import random
    from veil.rules.checksums import luhn_check_digit, verhoeff_check_digit
    rng = random.Random(0)
    for _ in range(500):
        payload = "".join(rng.choice("0123456789") for _ in range(11))
        assert verhoeff_valid(payload + verhoeff_check_digit(payload))
        assert luhn_valid(payload + luhn_check_digit(payload))
    assert verhoeff_check_digit("23456789012") == "4"        # 2345 6789 0124, used in other tests
    assert luhn_check_digit("411111111111111") == "1"        # 4111 1111 1111 1111
