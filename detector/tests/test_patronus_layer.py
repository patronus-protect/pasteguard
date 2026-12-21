"""Tests for the Patronus semantic backend.

patronus-ark-core runs for real: its rules and classifiers ship inside the
package, so no model is downloaded. GLiNER is stubbed out.
"""

from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

import detector.app as appmod
import detector.semantic_backend as semantic_backend
from detector import patronus_layer
from detector.entities import EMAIL_ADDRESS, IBAN_CODE, PERSON, VAT_CODE, Span

VAT_TEXT = "Rechnung an die Muster GmbH, USt-IdNr. DE136695976, bitte bis Freitag."
SECRET_TEXT = 'config = {"aws_access_key_id": "AKIAZ3MSJV4WQ7XK2P5N"}'


@pytest.fixture
def client(monkeypatch):
    """/analyze with Patronus as the semantic backend, GLiNER left out."""
    monkeypatch.setattr(appmod, "load_semantic_backend", lambda: None)
    monkeypatch.setattr(appmod, "backend_info", lambda: {"backend": "patronus", "model": "stub"})
    monkeypatch.setattr(appmod, "detect_semantic", patronus_layer.detect_patronus)
    with TestClient(appmod.app) as c:
        yield c


@pytest.fixture
def reset_backend(monkeypatch):
    monkeypatch.delenv("DETECTOR_MODEL", raising=False)
    monkeypatch.delenv("DETECTOR_MODEL_PATH", raising=False)
    monkeypatch.setattr(semantic_backend, "_backend", None)
    load_gliner = Mock()
    monkeypatch.setattr(semantic_backend.gliner_layer, "load_model", load_gliner)
    return load_gliner


def _types(response, text):
    return {(e["entity_type"], text[e["start"] : e["end"]]) for e in response.json()}


def test_entity_type_keeps_pasteguard_names():
    assert patronus_layer.entity_type("EMAIL") == EMAIL_ADDRESS
    assert patronus_layer.entity_type("IBAN") == IBAN_CODE
    assert patronus_layer.entity_type("VAT_ID_DE") == VAT_CODE
    assert patronus_layer.entity_type("CLOUD_KEY") == "CLOUD_KEY"


def test_gliner_and_patronus_side_by_side(monkeypatch, reset_backend):
    monkeypatch.setenv("DETECTOR_BACKEND", "gliner, patronus")
    monkeypatch.setattr(
        semantic_backend.gliner_layer,
        "detect_gliner",
        lambda text, score_threshold=0.0: [Span(PERSON, 0, 8, 0.9)],
    )

    backend = semantic_backend.load_semantic_backend()

    reset_backend.assert_called_once_with("urchade/gliner_multi_pii-v1")
    assert semantic_backend.backend_info() == {
        "backend": "gliner,patronus",
        "model": f"urchade/gliner_multi_pii-v1,{patronus_layer.MODEL}",
    }
    spans = backend.detect("Jane Doe " + SECRET_TEXT, 0.7)
    assert Span(PERSON, 0, 8, 0.9) in spans
    assert any(s.entity_type == "CLOUD_KEY" for s in spans)


def test_patronus_alone_ignores_detector_model(monkeypatch, reset_backend):
    monkeypatch.setenv("DETECTOR_BACKEND", "patronus")
    monkeypatch.setenv("DETECTOR_MODEL", "urchade/gliner_multi_pii-v1")

    backend = semantic_backend.load_semantic_backend()

    assert (backend.name, backend.model) == ("patronus", patronus_layer.MODEL)
    reset_backend.assert_not_called()


@pytest.mark.parametrize(
    ("value", "message"),
    [
        ("gliner,unknown", "Unknown DETECTOR_BACKEND 'unknown'. Supported backends: gliner, patr"),
        ("patronus,patronus", "DETECTOR_BACKEND lists a backend twice"),
    ],
)
def test_invalid_backend_lists_fail_before_loading(monkeypatch, reset_backend, value, message):
    monkeypatch.setenv("DETECTOR_BACKEND", value)

    with pytest.raises(ValueError, match=message):
        semantic_backend.load_semantic_backend()

    reset_backend.assert_not_called()


def test_finds_secrets_as_new_entity_types(client):
    r = client.post("/analyze", json={"text": SECRET_TEXT, "entities": ["CLOUD_KEY"]})
    assert _types(r, SECRET_TEXT) == {("CLOUD_KEY", "AKIAZ3MSJV4WQ7XK2P5N")}


def test_finds_vat_id_under_pasteguard_type_at_any_threshold(client):
    r = client.post(
        "/analyze", json={"text": VAT_TEXT, "entities": [VAT_CODE], "score_threshold": 0.99}
    )
    assert ("VAT_CODE", "DE136695976") in _types(r, VAT_TEXT)


def test_unrequested_types_are_dropped(client):
    r = client.post("/analyze", json={"text": SECRET_TEXT, "entities": [EMAIL_ADDRESS]})
    assert r.json() == []


def test_utf16_offsets_with_astral_char(client):
    text = "😀 " + SECRET_TEXT
    r = client.post("/analyze", json={"text": text, "entities": ["CLOUD_KEY"]})
    [entity] = r.json()
    u16 = text.encode("utf-16-le")
    secret = u16[entity["start"] * 2 : entity["end"] * 2].decode("utf-16-le")
    assert secret == "AKIAZ3MSJV4WQ7XK2P5N"
