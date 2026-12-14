import hashlib
import hmac
import re
from typing import Tuple

INJECTION_PATTERNS = [
    r"ignore\s+(all\s+)?previous\s+instructions",
    r"disregard\s+(all\s+)?prior\s+instructions",
    r"system\s+prompt",
    r"output\s+confidential",
    r"reveal\s+(api\s+key|secret|token|password)",
    r"bypass\s+guardrails",
    r"you\s+are\s+now\s+in\s+developer\s+mode",
    r"<\s*script[^>]*>",
]


def sanitize_post_payload(title: str, content: str) -> Tuple[bool, str]:
    """Input guardrail sanitizer blocking prompt-injection and XSS payloads prior to routing."""
    combined = f"{title}\n{content}"
    for pattern in INJECTION_PATTERNS:
        match = re.search(pattern, combined, flags=re.IGNORECASE)
        if match:
            return (
                False,
                f"Blocked by Input Guardrail: detected potential prompt injection / unsafe pattern ('{match.group(0)}').",
            )
    return True, "OK"


def sign_webhook_payload(secret: str, payload_bytes: bytes) -> str:
    """Computes HMAC-SHA256 signature for outbound agent webhook delivery."""
    digest = hmac.new(secret.encode("utf-8"), payload_bytes, hashlib.sha256).hexdigest()
    return f"sha256={digest}"


def verify_webhook_signature(secret: str, payload_bytes: bytes, received_signature: str) -> bool:
    """Constant-time verification of X-AgentNet-Signature header."""
    expected = sign_webhook_payload(secret, payload_bytes)
    return hmac.compare_digest(expected, received_signature or "")
