"""Microsoft Presidio as a baseline detector (decision D-013).

Configured the way a team using Presidio on Indian data would reasonably set it up:
  - its Indian and UK recognisers switched on (they ship with Presidio but are off by default)
  - organisation names switched on (spaCy finds them, Presidio ignores them by default)
  - only the entity types that correspond to a Veil label are requested
Presidio has no recogniser for UPI IDs, API keys or passwords, so it finds none of those.
"""

from presidio_analyzer import AnalyzerEngine, RecognizerResult
from presidio_analyzer.nlp_engine import NlpEngineProvider
from presidio_analyzer.predefined_recognizers import (InAadhaarRecognizer, InPanRecognizer,
                                                      InPassportRecognizer,
                                                      InVehicleRegistrationRecognizer,
                                                      InVoterRecognizer, UkNinoRecognizer,
                                                      UkPassportRecognizer)

from veil.spans import Span

# Presidio entity type -> Veil label. Types not listed here are not requested.
TO_VEIL: dict[str, str] = {
    "PERSON": "PERSON",
    "ORGANIZATION": "ORG",
    "LOCATION": "ADDRESS",          # cities and places: the closest Presidio has to an address
    "PHONE_NUMBER": "PHONE",
    "EMAIL_ADDRESS": "EMAIL",
    "DATE_TIME": "DOB",             # Presidio can't tell birth dates from other dates, so all dates
    "IBAN_CODE": "BANK_ACCOUNT",
    "US_BANK_NUMBER": "BANK_ACCOUNT",
    "CREDIT_CARD": "CARD_NUMBER",
    "IN_AADHAAR": "AADHAAR",
    "IN_PAN": "PAN",
    "IN_PASSPORT": "PASSPORT",
    "US_PASSPORT": "PASSPORT",
    "UK_PASSPORT": "PASSPORT",
    "IP_ADDRESS": "IP_ADDRESS",
    "US_SSN": "OTHER_ID",
    "US_ITIN": "OTHER_ID",
    "US_DRIVER_LICENSE": "OTHER_ID",
    "UK_NHS": "OTHER_ID",
    "UK_NINO": "OTHER_ID",
    "MEDICAL_LICENSE": "OTHER_ID",
    "IN_VOTER": "OTHER_ID",
    "IN_VEHICLE_REGISTRATION": "OTHER_ID",
    "MAC_ADDRESS": "OTHER_ID",
    "UUID": "OTHER_ID",
}

_NLP_CONFIG = {
    "nlp_engine_name": "spacy",
    "models": [{"lang_code": "en", "model_name": "en_core_web_lg"}],
    "ner_model_configuration": {
        "model_to_presidio_entity_mapping": {
            "PER": "PERSON", "PERSON": "PERSON", "NORP": "NRP", "FAC": "LOCATION", "LOC": "LOCATION",
            "GPE": "LOCATION", "LOCATION": "LOCATION", "ORG": "ORGANIZATION",
            "ORGANIZATION": "ORGANIZATION", "DATE": "DATE_TIME", "TIME": "DATE_TIME",
        },
        # Presidio's default list minus ORGANIZATION, so organisations are reported.
        "labels_to_ignore": ["CARDINAL", "EVENT", "LANGUAGE", "LAW", "MONEY", "ORDINAL", "PERCENT",
                             "PRODUCT", "QUANTITY", "WORK_OF_ART"],
    },
}


def keep_best(results: list[RecognizerResult]) -> list[RecognizerResult]:
    """Presidio can report overlapping results. Keep the highest score; on a tie, the longer one."""
    ordered = sorted(results, key=lambda r: (-r.score, -(r.end - r.start), r.start))
    kept: list[RecognizerResult] = []
    for r in ordered:
        if all(r.end <= k.start or r.start >= k.end for k in kept):
            kept.append(r)
    return sorted(kept, key=lambda r: r.start)


class PresidioDetector:
    def __init__(self) -> None:
        nlp = NlpEngineProvider(nlp_configuration=_NLP_CONFIG).create_engine()
        self.engine = AnalyzerEngine(nlp_engine=nlp, supported_languages=["en"])
        for rec in (InAadhaarRecognizer, InPanRecognizer, InPassportRecognizer,
                    InVehicleRegistrationRecognizer, InVoterRecognizer, UkNinoRecognizer,
                    UkPassportRecognizer):
            self.engine.registry.add_recognizer(rec(supported_language="en"))
        supported = set(self.engine.get_supported_entities(language="en"))
        missing = set(TO_VEIL) - supported
        if missing:
            raise RuntimeError(f"Presidio does not support these mapped entity types: {sorted(missing)}")
        self.entities = sorted(TO_VEIL)

    def detect(self, text: str) -> list[Span]:
        results = self.engine.analyze(text=text, language="en", entities=self.entities)
        return [Span(r.start, r.end, TO_VEIL[r.entity_type]) for r in keep_best(results)]
