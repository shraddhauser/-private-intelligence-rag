# Threat model

## What this protects against

| Threat | Mitigation | Where |
|---|---|---|
| Personal records sent to a cloud model for simple personal questions | Tier 1 answers locally; nothing is sent | `router/classifier.py`, `orchestrator/workflow.py` |
| Emails, phone numbers (US-style and Indian), SSNs, Aadhaar-style numbers, PAN, dollar amounts, street addresses, titled names and some secrets reaching the cloud in Tier 2 | Regex scrubber replaces them with reversible tokens | `privacy/pii_scrubber.py` |
| A bug that skips scrubbing | Leak guard refuses any payload with a raw email, phone or SSN before it is sent (simulated and real cloud) | `pcc/server.py: assert_no_raw_pii` |
| Token map leaking | The vault lives in process memory and is cleared after each Tier 2 request | `privacy/entity_vault.py` |
| A stale or replayed attestation | Client checks nonce match, nonce reuse, 5-minute expiry, image hash and signature | `pcc/attestation.py` (simulated) |
| Unlimited queries against noisy retrieval scores | Laplace noise with an epsilon budget that refuses spending beyond it | `privacy/differential_privacy.py` |

## What it does not protect against

Measured misses are in `results/leakage_eval.json` (`missed` list) and in the `xfail` tests in `tests/adversarial/test_pii_attacks.py`.

- **Names without a title or lexicon entry**, and lower-case names: "Priya Sharma lives here", "meet imani brooks". The scrubber only finds names after `Dr.`, `Mr.`, `Landlord:` and similar, or names hard-coded from the synthetic data.
- **Contextual re-identification**: "my oncologist at the medical center on the hill" contains no regex-detectable PII but can identify a person. Diagnoses ("Oncology"), employers, places ("Palo Alto lab", "Bayview Medical Center") and dates are not scrubbed.
- **Obfuscated emails**: `ana[at]example.com`, `ben [at] example [dot] org`, `carla @ example.net`.
- **Numbers split or spelled out**: `415-555-\n0192`, `415 - 555 - 0192`, "four one five 555 0192", `SSN 078 05 1120`.
- **Identifiers without a pattern**: insurance policy numbers (`#883921`), booking codes (`KL92PA`), seat numbers, card numbers (a 16-digit card is only partly caught by the Aadhaar pattern), amounts in other currencies (`₹25,000`).
- **Secrets after a keyword phrase**: "the gate access code for the lab is #4092" captures the word "code" and leaves `#4092`. The same pattern also flags ordinary words after "code" ("code before") as secrets.
- **Partial address scrubs**: "120 Harbor Ave, Room 412" leaves "412".
- **PII in images, audio or attachments**: only text is handled.
- **Structure leakage**: the cloud sees how many people, emails and places are involved and how they relate.
- **A malicious or logging cloud provider** when the real API is used: there is no attestation for a third-party API.
- **Real hardware attestation**: the simulated flow uses a shared demo HMAC key that anyone with the code can use to sign a report.
- **Differential privacy guarantees for the answer**: noise is added to retrieval scores and the budget is tracked, but the noisy scores are not used downstream and the generated text is not privatised.

### Observed in the demo's own Tier 2 payload

For the query "Write a Python script implementing the protocol discussed with Dr. Sarah Jenkins.", the tokenised prompt sent to the simulated cloud still contained: the first name "Nitin", the gate code `#4092`, the insurance policy `#883921`, the room number `412`, "Bayview Medical Center", "Oncology" and "Palo Alto lab". Reproduce with `python -m scripts.render_cli_screens` or the snippet in `tests/integration/test_workflow_trace.py`.

## Assumptions

- The device and the Python process are trusted.
- Synthetic data only: every person, email and number in `data/` and `tests/fixtures/` is fictional.
