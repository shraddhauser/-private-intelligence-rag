"""Shared fixtures. Every test runs offline with the mock backend and the hashed embedder."""

import pytest

from src.ingestion.personal_data import PersonalContextLoader
from src.ingestion.vector_store import LocalHybridVectorStore
from src.pcc.attestation import EnclaveAttestationAuthority
from src.privacy.entity_vault import EphemeralEntityVault
from src.privacy.pii_scrubber import PIIScrubber


@pytest.fixture(autouse=True)
def _offline_defaults(monkeypatch):
    # Never pick up a developer's local model or embedder settings.
    monkeypatch.setenv("BACKEND_TYPE", "mock")
    monkeypatch.setenv("EMBEDDER", "hashed")
    monkeypatch.delenv("GGUF_MODEL_PATH", raising=False)
    monkeypatch.delenv("CLOUD_BACKEND", raising=False)
    monkeypatch.delenv("CLOUD_API_KEY", raising=False)
    # Attestation remembers used nonces at class level; isolate tests.
    EnclaveAttestationAuthority._consumed_nonces.clear()
    yield
    EnclaveAttestationAuthority._consumed_nonces.clear()


@pytest.fixture
def vault():
    return EphemeralEntityVault()


@pytest.fixture
def scrubber(vault):
    return PIIScrubber(vault)


@pytest.fixture(scope="session")
def personal_docs():
    return PersonalContextLoader().load_all()


@pytest.fixture
def store(personal_docs):
    s = LocalHybridVectorStore()
    s.add_documents(personal_docs)
    return s
