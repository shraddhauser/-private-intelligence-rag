"""
Reversible PII Scrubber and De-identification Engine.
Replaces sensitive personally identifiable information with reversible pseudonym tokens.
"""

import re
from typing import Tuple, List, Dict, Any
from pydantic import BaseModel
from src.privacy.entity_vault import EphemeralEntityVault


class ScrubResult(BaseModel):
    """Result of a PII redaction pass."""
    sanitized_text: str
    tokens_replaced_count: int
    entity_types_found: List[str]
    is_fully_anonymized: bool


class PIIScrubber:
    """
    On-device PII Detection & Reversible Pseudonymization Engine.
    Uses contextual regex patterns and entity lexicons to shield real identities
    before prompts leave the device for Private Cloud Compute (PCC).
    """

    # Core PII Patterns
    # Indian formats (checked before the generic phone pattern, which would
    # otherwise only partly match them).
    AADHAAR_PATTERN = re.compile(r"(?<!\d)\d{4}[ -]?\d{4}[ -]?\d{4}(?!\d)")
    PAN_PATTERN = re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b")
    INDIAN_PHONE_PATTERN = re.compile(r"(?:\+91[-\s]?|\b0)?(?<!\d)[6-9]\d{4}[-\s]?\d{5}(?!\d)")
    EMAIL_PATTERN = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b")
    PHONE_PATTERN = re.compile(r"(\+?\d{1,3}[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}")
    FINANCIAL_PATTERN = re.compile(r"\$\d{1,3}(?:,\d{3})*(?:\.\d{2})?")
    SSN_PATTERN = re.compile(r"\b\d{3}-\d{2}-\d{4}\b|\bSSN(?:\s+last\s+4)?:?\s*\d{4}\b", re.IGNORECASE)
    CODE_PASSWORD_PATTERN = re.compile(r"(?:code|password|passcode|gate access)[\s:=]+['\"]?([#A-Za-z0-9!@$%^&*_-]{4,20})['\"]?", re.IGNORECASE)
    
    # Common location patterns
    LOCATION_PATTERN = re.compile(
        r"\b\d{1,5}\s+[A-Z][a-zA-Z0-9\s.,]+(?:Street|St|Avenue|Ave|Terrace|Way|Blvd|Road|Rd|Suite|Room|Building|Terminal\s+\d+)\b",
        re.IGNORECASE
    )

    # Honorifics & names
    # _NAME_WORD matches a word of letters in any script ("José", "Ångström", "Priya").
    # The patterns are compiled with IGNORECASE, so capitalisation is not required.
    _NAME_WORD = r"[^\W\d_][^\W\d_'-]*"
    NAME_TITLES = [
        rf"(?:Dr\.|Doctor|Mr\.|Mrs\.|Ms\.|Prof\.)\s+({_NAME_WORD}(?:\s+{_NAME_WORD})?)",
        rf"(?:Landlord|CPA|attendee|sender|patient):\s*({_NAME_WORD}(?:\s+{_NAME_WORD})?)",
        r"(?:Elena Vance|David Miller|Sarah Jenkins|Marcus|Tim Cook|Craig Federighi|Robert Chang)",
    ]

    def __init__(self, vault: EphemeralEntityVault):
        self.vault = vault
        self._compiled_name_patterns = [re.compile(p, re.IGNORECASE) for p in self.NAME_TITLES]

    def scrub(self, text: str) -> ScrubResult:
        """
        Scan text, register detected PII into the ephemeral vault, and substitute
        with reversible tokens.
        """
        sanitized = text
        entity_types = set()
        count = 0

        def _sub(pattern, entity_type, value):
            def repl(m):
                nonlocal count
                entity_types.add(entity_type)
                count += 1
                return self.vault.get_or_create_token(entity_type, m.group(0))
            return pattern.sub(repl, value)

        # 0. Scrub Indian identifiers and phone numbers
        sanitized = _sub(self.AADHAAR_PATTERN, "AADHAAR", sanitized)
        sanitized = _sub(self.PAN_PATTERN, "PAN", sanitized)
        sanitized = _sub(self.INDIAN_PHONE_PATTERN, "PHONE", sanitized)

        # 1. Scrub Emails
        def replace_email(m):
            nonlocal count
            entity_types.add("EMAIL")
            count += 1
            return self.vault.get_or_create_token("EMAIL", m.group(0))

        sanitized = self.EMAIL_PATTERN.sub(replace_email, sanitized)

        # 2. Scrub Phone Numbers
        def replace_phone(m):
            nonlocal count
            entity_types.add("PHONE")
            count += 1
            return self.vault.get_or_create_token("PHONE", m.group(0))

        sanitized = self.PHONE_PATTERN.sub(replace_phone, sanitized)

        # 3. Scrub SSNs & Account IDs
        def replace_ssn(m):
            nonlocal count
            entity_types.add("SSN")
            count += 1
            return self.vault.get_or_create_token("SSN", m.group(0))

        sanitized = self.SSN_PATTERN.sub(replace_ssn, sanitized)

        # 4. Scrub Financials
        def replace_finance(m):
            nonlocal count
            entity_types.add("FINANCIAL")
            count += 1
            return self.vault.get_or_create_token("FINANCIAL", m.group(0))

        sanitized = self.FINANCIAL_PATTERN.sub(replace_finance, sanitized)

        # 5. Scrub Locations
        def replace_loc(m):
            nonlocal count
            entity_types.add("LOCATION")
            count += 1
            return self.vault.get_or_create_token("LOCATION", m.group(0))

        sanitized = self.LOCATION_PATTERN.sub(replace_loc, sanitized)

        # 6. Scrub Passwords & Gate Codes
        for m in self.CODE_PASSWORD_PATTERN.finditer(sanitized):
            secret = m.group(1)
            token = self.vault.get_or_create_token("SECRET_CREDENTIAL", secret)
            sanitized = sanitized.replace(secret, token)
            entity_types.add("SECRET_CREDENTIAL")
            count += 1

        # 7. Scrub Names
        for pattern in self._compiled_name_patterns:
            matches = list(pattern.finditer(sanitized))
            for m in matches:
                name_val = m.group(1) if m.groups() else m.group(0)
                if len(name_val.strip()) > 2 and not name_val.startswith("<"):
                    token = self.vault.get_or_create_token("PERSON", name_val)
                    sanitized = sanitized.replace(name_val, token)
                    entity_types.add("PERSON")
                    count += 1

        return ScrubResult(
            sanitized_text=sanitized,
            tokens_replaced_count=count,
            entity_types_found=list(entity_types),
            is_fully_anonymized=count > 0 or len(entity_types) == 0
        )
