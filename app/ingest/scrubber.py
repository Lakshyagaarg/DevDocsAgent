from __future__ import annotations

import re

# Ordered from most specific to most generic to avoid partial overwrites
_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    # Private key blocks
    (
        re.compile(
            r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----.*?-----END [A-Z0-9 ]*PRIVATE KEY-----",
            flags=re.DOTALL,
        ),
        "[REDACTED_PRIVATE_KEY]",
    ),
    # Common cloud & LLM API keys
    (re.compile(r"\bAIza[0-9A-Za-z\-_]{35,}\b"), "[REDACTED_GOOGLE_API_KEY]"),
    (re.compile(r"\bsk-[A-Za-z0-9\-_]{20,}\b"), "[REDACTED_API_KEY]"),
    (re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b"), "[REDACTED_GITHUB_TOKEN]"),
    (re.compile(r"\bAKIA[0-9A-Z]{16}\b"), "[REDACTED_AWS_KEY]"),
    # Bearer tokens
    (
        re.compile(r"(?i)(Bearer\s+)[A-Za-z0-9\-._~+/]+=*"),
        r"\1[REDACTED_TOKEN]",
    ),
    # Inline key/secret/password/token assignments (env or Python code)
    (
        re.compile(
            r"""(?i)\b([A-Za-z0-9_]*(?:api[_-]?key|secret|password|passwd|access[_-]?token|auth[_-]?token))\b(\s*[:=]\s*)(["']?)([^"'\s,;]+)\3"""
        ),
        r"\1\2\3[REDACTED]\3",
    ),
]


def scrub(text: str) -> str:
    """Redact common API keys, tokens, passwords, and private keys before LLM calls."""
    if not text:
        return text

    redacted = text
    for pattern, replacement in _PATTERNS:
        redacted = pattern.sub(replacement, redacted)
    return redacted
