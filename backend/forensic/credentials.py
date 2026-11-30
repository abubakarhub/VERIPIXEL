"""Read trusted embedded C2PA creation claims without network requests."""

from functools import lru_cache
from io import BytesIO
from pathlib import Path

import c2pa


AI_CREATED = "http://cv.iptc.org/newscodes/digitalsourcetype/trainedAlgorithmicMedia"
ANCHORS = Path(__file__).with_name("c2pa-trust-anchors.pem")


@lru_cache(maxsize=1)
def _settings():
    return {"verify": {"remote_manifest_fetch": False, "ocsp_fetch": False, "verify_trust": True},
            "trust": {"trust_anchors": ANCHORS.read_text(encoding="utf-8")}}


def trusted_ai_creation(content, format_):
    """Return evidence from the trusted, file-bound creation claim, if present."""
    if b"c2pa" not in content:
        return None
    try:
        with c2pa.Context.from_dict(_settings()) as context:
            with c2pa.Reader(f"image/{format_.lower()}", BytesIO(content), context=context) as reader:
                if reader.get_validation_state() != "Trusted":
                    return None
                manifest = reader.get_active_manifest() or {}
                for assertion in manifest.get("assertions", []):
                    if assertion.get("label") in {"c2pa.actions", "c2pa.actions.v2"}:
                        for action in assertion.get("data", {}).get("actions", []):
                            if action.get("action") == "c2pa.created" and action.get("digitalSourceType") == AI_CREATED:
                                signature = manifest.get("signature_info") or {}
                                agent = action.get("softwareAgent")
                                return {
                                    "signer": signature.get("common_name") or signature.get("issuer"),
                                    "tool": agent.get("name") if isinstance(agent, dict) else agent,
                                }
    except (c2pa.C2paError, OSError, ValueError, TypeError, AttributeError):
        return None
    return None
