# Nemotron-PII → Veil label mapping

Generated from `src/veil/data/nemotron.py`, which is the source of truth. Decisions: D-006, D-007.

| Veil label | Nemotron labels |
|---|---|
| PERSON | `first_name`, `last_name` |
| ORG | `company_name` |
| ADDRESS | `street_address`, `postcode`, `coordinate`; plus `city`, `county`, `state` **only when touching a street address or postcode** |
| PHONE | `phone_number`, `fax_number` |
| EMAIL | `email` |
| DOB | `date_of_birth` |
| BANK_ACCOUNT | `account_number` |
| CARD_NUMBER | `credit_debit_card` |
| AADHAAR | *(none: comes from Gemini-generated Indian data and rules)* |
| PAN | *(none: comes from Gemini-generated Indian data and rules)* |
| UPI_ID | *(none: comes from Gemini-generated Indian data and rules)* |
| PASSPORT | *(none: comes from Gemini-generated Indian data and rules)* |
| IP_ADDRESS | `ipv4`, `ipv6` |
| API_KEY | `api_key` |
| PASSWORD | `password`, `pin`, `cvv` |
| OTHER_ID | `ssn`, `national_id`, `tax_id`, `medical_record_number`, `health_plan_beneficiary_number`, `certificate_license_number`, `customer_id`, `employee_id`, `unique_id`, `biometric_identifier`, `device_identifier`, `vehicle_identifier`, `license_plate`, `user_name`, `mac_address` |

**Merging rules:**
- A first name and last name next to each other (separated only by spaces) become **one** PERSON span.
- Address parts separated by spaces, a comma or a newline become **one** ADDRESS span.

**Ignored in training** (the model is taught neither way): `http_cookie`, `url`

**Not sensitive in Veil's scope:** `age`, `bank_routing_number`, `blood_type`, `country`, `date`, `date_time`, `education_level`, `employment_status`, `gender`, `language`, `occupation`, `political_view`, `race_ethnicity`, `religious_belief`, `sexuality`, `swift_bic`, `time`

**Known data limitation:** some ID-like values in Nemotron are not labelled at all (for example, a 'Policy Number' column). Our hand-checked test set will show whether the model learned to miss these.
