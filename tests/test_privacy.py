"""
Tests for Privacy Guard, Reversible Token Masking, and Differential Privacy.
"""

from src.privacy.differential_privacy import DifferentialPrivacyEngine
from src.privacy.entity_vault import EphemeralEntityVault
from src.privacy.pii_scrubber import PIIScrubber


def test_reversible_entity_vault():
    vault = EphemeralEntityVault()
    t1 = vault.get_or_create_token("PERSON", "Dr. Sarah Jenkins")
    t2 = vault.get_or_create_token("EMAIL", "sarah.jenkins@example.com")

    assert t1 == "<PERSON_1>"
    assert t2 == "<EMAIL_1>"

    cloud_text = "Analysis completed for <PERSON_1> at <EMAIL_1>."
    restored = vault.restore_entities(cloud_text)
    assert restored == "Analysis completed for Dr. Sarah Jenkins at sarah.jenkins@example.com."


def test_pii_scrubber_replaces_all_sensitive_tokens():
    vault = EphemeralEntityVault()
    scrubber = PIIScrubber(vault)
    sample = "Call Dr. Sarah Jenkins at +1-415-555-0192 or email sarah.jenkins@example.com regarding rent of $3,800."

    res = scrubber.scrub(sample)
    assert res.is_fully_anonymized
    assert "sarah.jenkins@example.com" not in res.sanitized_text
    assert "+1-415-555-0192" not in res.sanitized_text
    assert "$3,800" not in res.sanitized_text
    assert "<EMAIL_1>" in res.sanitized_text or "<EMAIL_2>" in res.sanitized_text


def test_differential_privacy_noise_and_budget():
    dp = DifferentialPrivacyEngine(initial_budget_epsilon=5.0)
    noisy_val, report = dp.apply_laplace_noise(0.85, sensitivity_delta=0.1, epsilon=0.5)

    assert report.epsilon_spent == 0.5
    assert report.remaining_budget == 4.5
    assert report.noise_mechanism == "Laplace"
    assert isinstance(noisy_val, float)
