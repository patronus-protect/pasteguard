"""Patronus semantic backend: the PII and secrets rules of patronus-ark-core.

Selected with DETECTOR_BACKEND=gliner,patronus (beside GLiNER) or
DETECTOR_BACKEND=patronus (alone). The rules are compiled into the package (no
model download) and run in about a millisecond per text. The backend finds the
types PasteGuard already has (email, phone, card, IBAN, IP, VAT) plus about a
hundred national ID, tax, health and account numbers and eight kinds of secrets
(API_KEY, CLOUD_KEY, SECRET_TOKEN, CREDENTIAL, PRIVATE_KEY, PAYMENT_KEY,
CRYPTO_KEY, PASSWORD_HASH). Types PasteGuard has keep PasteGuard's name; every
other type keeps the Patronus name, so it is masked once it is listed in
`pii_detection.entities`.
"""

from __future__ import annotations

from typing import Any

from patronus_ark_core import __version__, presets

from .entities import (
    CREDIT_CARD,
    EMAIL_ADDRESS,
    IBAN_CODE,
    IP_ADDRESS,
    PHONE_NUMBER,
    VAT_CODE,
    Span,
)

# Reported as the backend's model on /health: the rules ship inside the package.
MODEL = f"patronus-ark-core=={__version__}"

# `balanced` also runs the scored rules (VAT IDs among them); `strict`, the
# package default, runs only rules that need no score.
_PRIVACY_CONFIG: dict[str, Any] = {
    "categories": ["pii", "dlp"],
    "pii_mode": "balanced",
    "download": "never",
}

_SAME_TYPE = {
    "EMAIL": EMAIL_ADDRESS,
    "PHONE": PHONE_NUMBER,
    "CREDITCARD": CREDIT_CARD,
    "IBAN": IBAN_CODE,
    "IP_ADDRESS": IP_ADDRESS,
}


def entity_type(label: str) -> str:
    """The /analyze entity type for a Patronus label."""
    if label.startswith("VAT_ID"):
        return VAT_CODE
    return _SAME_TYPE.get(label, label)


def load(_model: str) -> None:
    """Build the privacy scanner before serving, so the first request is not slow."""
    presets.shared_scanner(_PRIVACY_CONFIG)


def detect_patronus(text: str, _score_threshold: float = 0.0) -> list[Span]:
    """Patronus PII and secrets spans in codepoint offsets.

    The PII mode decides what is reported, so the request's score threshold
    (tuned for GLiNER's confidences) is not applied; scores are passed through.
    """
    if not text:
        return []
    report = presets.shared_scanner(_PRIVACY_CONFIG).scan(text)
    return [
        Span(entity_type(s["label"]), s["start_char"], s["end_char"], float(s.get("score", 1.0)))
        for result in report.get("native") or []
        for s in result.get("evidence_spans") or []
    ]
