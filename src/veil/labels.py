"""The label set: every type of sensitive data Veil detects (decisions D-005 and D-007).

This file is the single source of truth. Rules, training and evaluation all import from here.
All example values below are fake.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Label:
    name: str          # the tag used everywhere, e.g. "PERSON"
    description: str   # what counts as this type
    example: str       # a fake example value


LABELS: tuple[Label, ...] = (
    Label("PERSON", "A person's name (first, last or full). Not titles such as 'Mr' on their own.", "Ananya Iyer"),
    Label("ORG", "A named company, bank, hospital or other organisation. Masking it is a gateway setting.", "Kestrel Finance Pvt Ltd"),
    Label("ADDRESS", "A street address or a meaningful part of one (house, street, area, city with PIN code).", "14 Lotus Lane, Indiranagar, Bengaluru 560038"),
    Label("PHONE", "A phone number, Indian or international, in any format.", "+91 98765 43210"),
    Label("EMAIL", "An email address.", "ananya.iyer@example.com"),
    Label("DOB", "A date of birth. Only dates with birth words nearby; other dates are not sensitive.", "12/04/1994"),
    Label("BANK_ACCOUNT", "A bank account number (including IBANs).", "50100234567812"),
    Label("CARD_NUMBER", "A payment card number (credit or debit).", "4111 1111 1111 1111"),
    Label("AADHAAR", "A 12-digit Aadhaar number (passes the Verhoeff checksum).", "2345 6789 0124"),
    Label("PAN", "An Indian PAN: 5 letters, 4 digits, 1 letter.", "ABCPE1234F"),
    Label("UPI_ID", "A UPI payment address of the form name@bank.", "ananya.iyer@okaxis"),
    Label("PASSPORT", "A passport number.", "K1234567"),
    Label("IP_ADDRESS", "An IPv4 or IPv6 address.", "203.0.113.42"),
    Label("API_KEY", "An API key, access token or similar machine credential.", "sk-test-FAKE0000000000000000"),
    Label("PASSWORD", "A password, PIN, OTP, CVV or other human secret.", "Monsoon@2024"),
    Label("OTHER_ID", "Any other ID tied to a person: SSN, national/tax ID, medical record, licence, customer/employee ID, username, device ID, vehicle number.", "CUST-00482913"),
)

LABEL_NAMES: tuple[str, ...] = tuple(label.name for label in LABELS)
BY_NAME: dict[str, Label] = {label.name: label for label in LABELS}


# Short definitions for LLM prompts (the Gemini training-data generator and the Gemini detector).
LABEL_GUIDE = """\
PERSON: people's names (full or partial). Not job titles, not famous people used as examples.
ORG: named companies, banks, hospitals, schools, government offices. Not products (Google Pay, Excel).
ADDRESS: a street address with the city/state/PIN next to it, as one tag. Not a city on its own.
PHONE: phone or fax numbers, including +91 and toll-free numbers. Not short codes like 100 or 1930.
EMAIL: every email address, including company, support, alert and no-reply addresses.
DOB: dates of birth only. Other dates (meetings, deadlines, expiry) are NOT tagged.
BANK_ACCOUNT: bank or loan account numbers, IBANs. Not IFSC, SWIFT or MICR codes.
CARD_NUMBER: full debit/credit card numbers. Not expiry dates. A CVV is PASSWORD.
AADHAAR: 12-digit Aadhaar numbers. Not masked ones like XXXX XXXX 1234.
PAN: PAN numbers (5 letters, 4 digits, 1 letter).
UPI_ID: UPI addresses like name@okhdfc.
PASSPORT: passport numbers.
IP_ADDRESS: IPv4 or IPv6 addresses.
API_KEY: API keys, tokens, session IDs, secrets: the value only, not the variable name.
PASSWORD: passwords, PINs, OTPs, CVVs, door codes: the value only.
OTHER_ID: IDs pointing to a person or their account: customer/employee/policy/member ID, username, roll number,
  patient ID (UHID/MRN), vehicle registration, driving licence, voter ID, device serial, MAC address.
NOT tagged: order/invoice/ticket/claim/transaction numbers, UTR, PNR, cheque numbers, IFSC, GSTIN,
  amounts of money, ordinary dates, cities alone, last 4 digits alone, already-masked values, placeholders."""
