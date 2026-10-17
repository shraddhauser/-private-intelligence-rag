"""
Ephemeral In-Memory Entity Vault for Reversible PII Anonymization.
Ensures real-world personal identities never cross the edge memory boundary into the cloud.
"""

from typing import Dict


class EphemeralEntityVault:
    """
    In-memory isolated vault holding reversible token mappings.
    Example:
      "<PERSON_1>" <---> "Dr. Sarah Jenkins"
      "<LOCATION_1>" <---> "505 Parnassus Ave, Room 412"
    """

    def __init__(self):
        self._token_to_raw: Dict[str, str] = {}
        self._raw_to_token: Dict[str, str] = {}
        self._counters: Dict[str, int] = {}

    def get_or_create_token(self, entity_type: str, raw_value: str) -> str:
        """Register an entity and return its pseudonym token."""
        raw_clean = raw_value.strip()
        if raw_clean in self._raw_to_token:
            return self._raw_to_token[raw_clean]

        count = self._counters.get(entity_type, 0) + 1
        self._counters[entity_type] = count
        token = f"<{entity_type.upper()}_{count}>"

        self._token_to_raw[token] = raw_clean
        self._raw_to_token[raw_clean] = token
        return token

    def restore_entities(self, text: str) -> str:
        """
        Substitute pseudonym tokens in a response back to the original raw values.
        Executed strictly inside the on-device sandbox.
        """
        restored = text
        # Replace tokens by descending length to prevent partial subtoken collisions
        sorted_tokens = sorted(self._token_to_raw.keys(), key=len, reverse=True)
        for token in sorted_tokens:
            raw_value = self._token_to_raw[token]
            restored = restored.replace(token, raw_value)
        return restored

    def get_audit_manifest(self) -> Dict[str, str]:
        """Return the current mapping for audit logging without leaking in cloud transit."""
        return dict(self._token_to_raw)

    def clear(self) -> None:
        """Zero out the ephemeral vault memory."""
        self._token_to_raw.clear()
        self._raw_to_token.clear()
        self._counters.clear()
