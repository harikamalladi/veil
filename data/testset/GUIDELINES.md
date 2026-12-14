# Test set labelling guidelines

These rules say exactly what to mark in the test set. You use them when checking each document.
Decision: D-010. Every value in the test set is fake.

## General rules
- **Mark the whole value, nothing more.** No quotes, brackets or full stop around it.
  Spaces and dashes *inside* the value are included: `+91 98765 43210`, `2345 6789 0124`.
- **One item, one span.** "Ananya Iyer" is one PERSON, not two.
- **Mark every occurrence.** If a name appears three times, mark it three times.
- **When unsure, ask:** "If this reached a stranger, could it point to a real person or unlock something?"
  If yes, mark it. If no, leave it.

## What each label covers

| Label | Mark | Do NOT mark |
|---|---|---|
| PERSON | full or partial names: `Ananya Iyer`, `Ravi`, `Mrs. Iyer` → only `Iyer` | titles on their own (`Dr`, `Sir`), job titles, fictional or famous people used as examples ("like Einstein") |
| ORG | named companies, banks, hospitals, schools, government offices | product names (`Google Pay`, `Excel`), generic words ("the bank") |
| ADDRESS | a street address with whatever city/state/PIN sits right next to it, as one span | a city, state or country on its own ("I moved to Pune") |
| PHONE | any phone or fax number, with its `+91` / brackets, including toll-free numbers | short codes that aren't full numbers ("dial 100") |
| EMAIL | email addresses | |
| DOB | a date of birth: shown by birth words ("born", "DOB", "date of birth") or a DOB field or column | any other date: meetings, deadlines, expiry dates |
| BANK_ACCOUNT | account numbers (savings, current, loan), IBANs | IFSC, SWIFT, routing and sort codes (they identify a branch, not a person) |
| CARD_NUMBER | the full card number | expiry date (not sensitive); CVV is PASSWORD |
| AADHAAR | 12-digit Aadhaar numbers | masked forms like `XXXX XXXX 0124` (already hidden) |
| PAN | PAN numbers like `ABCPE1234F` | |
| UPI_ID | UPI addresses like `ravi@okaxis` | |
| PASSPORT | passport numbers | |
| IP_ADDRESS | IPv4 and IPv6 addresses | version numbers like `1.2.3.4` when clearly a version |
| API_KEY | API keys, access tokens, session IDs, secrets in code or URLs: **the value only** | the variable name (`API_KEY =`), placeholder text like `<your-key-here>` |
| PASSWORD | passwords, PINs, OTPs, CVVs, door/gate codes: **the value only** | the word "password", rules like "8+ characters" |
| OTHER_ID | IDs that point to **a person or their account**: customer ID, employee ID, policy number, member ID, SSN, national insurance number, licence number, vehicle and engine number, username or profile handle, user ID in an app, student roll number, hospital patient ID (UHID/MRN), frequent-flyer number, device serial, MAC address | IDs of **an event or a document**: order number, invoice number, ticket number, claim number, transaction reference, PNR, cheque number |

## Things that look sensitive but are not (leave them unmarked)
- ordinary dates and times
- IFSC / SWIFT / routing codes
- order, invoice, ticket, claim and transaction numbers (including UTR), PNRs, cheque numbers, courier tracking numbers
- business registration numbers such as GSTIN (they identify a business, and are printed on invoices)
- MICR codes (like IFSC, they identify a bank branch)
- the last 4 digits of a card or account on their own
- public helpline short codes ("1930", "dial 100")
- cities or countries on their own
- amounts of money
- masked values that are already hidden (`XXXX-1234`, `****`)
- placeholders (`<API_KEY>`, `your-password-here`)
- example domains used as examples (`example.com` itself, in "use example.com for testing")
