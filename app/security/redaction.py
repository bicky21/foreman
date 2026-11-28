"""Secret detection and redaction, shared by logs, tool outputs and the secret scanner.

One rule set is used everywhere, so a key the scanner can find is also a key
the audit log will never write in clear text.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class SecretRule:
    id: str
    description: str
    pattern: re.Pattern[str]
    severity: str  # "critical" | "high" | "medium"
    group: int = 0  # regex group that holds the secret itself


def _r(p: str, flags: int = 0) -> re.Pattern[str]:
    return re.compile(p, flags)


# Provider-specific formats first (high precision), generic rules last.
SECRET_RULES: tuple[SecretRule, ...] = (
    SecretRule("private-key", "PEM private key block", _r(r"-----BEGIN (?:[A-Z ]+ )?PRIVATE KEY-----"), "critical"),
    SecretRule("aws-access-key", "AWS access key ID", _r(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"), "critical"),
    SecretRule("github-token", "GitHub token", _r(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{36,}\b|\bgithub_pat_[A-Za-z0-9_]{40,}\b"), "critical"),
    SecretRule("anthropic-key", "Anthropic API key", _r(r"\bsk-ant-[A-Za-z0-9_\-]{20,}"), "critical"),
    SecretRule("openai-key", "OpenAI API key", _r(r"\bsk-(?:proj-|svcacct-)?[A-Za-z0-9_\-]{32,}"), "critical"),
    SecretRule("groq-key", "Groq API key", _r(r"\bgsk_[A-Za-z0-9]{40,}\b"), "critical"),
    SecretRule("google-api-key", "Google API key", _r(r"\bAIza[0-9A-Za-z_\-]{35}\b"), "high"),
    SecretRule("slack-token", "Slack token", _r(r"\bxox[abprs]-[A-Za-z0-9-]{10,}\b"), "high"),
    SecretRule("stripe-key", "Stripe secret key", _r(r"\b(?:sk|rk)_live_[A-Za-z0-9]{20,}\b"), "critical"),
    SecretRule("jwt", "JSON Web Token", _r(r"\beyJ[A-Za-z0-9_\-]{8,}\.eyJ[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]{8,}\b"), "medium"),
    SecretRule(
        "url-credentials",
        "Password inside a connection URL",
        _r(r"\b[a-z][a-z0-9+.\-]*://[^/\s:@]+:([^/\s:@]{3,})@", re.IGNORECASE),
        "high",
        group=1,
    ),
    SecretRule(
        "generic-assignment",
        "Hard-coded credential assignment",
        _r(
            r"""(?i)\b[\w.\-]*(?:password|passwd|pwd|secret|token|api[_\-]?key|access[_\-]?key|auth)[\w.\-]*"""
            r"""\s*[:=]\s*["']([^"'\s]{8,})["']"""
        ),
        "medium",
        group=1,
    ),
)

_PLACEHOLDERS = re.compile(r"(?i)^(?:x+|\*+|<[^>]+>|\$\{?\w+\}?|changeme|your[_\-]?\w*|example\w*|dummy\w*|test\w*|placeholder|none|null)$")


def shannon_entropy(text: str) -> float:
    """Bits per character. Random keys score ~4.5-6, English words ~2.5-3.5."""
    if not text:
        return 0.0
    counts = Counter(text)
    n = len(text)
    return -sum(c / n * math.log2(c / n) for c in counts.values())


def is_placeholder(value: str) -> bool:
    return bool(_PLACEHOLDERS.match(value.strip()))


def mask(value: str) -> str:
    """Keep just enough to recognise the secret: 'gsk_abcd...' -> 'gsk_****(52)'."""
    keep = 4 if len(value) >= 12 else 0
    return f"{value[:keep]}****({len(value)})"


@dataclass(frozen=True)
class SecretMatch:
    rule: SecretRule
    start: int
    end: int
    value: str


def find_secrets(text: str) -> list[SecretMatch]:
    """All non-overlapping secret matches in `text`, highest-precision rule wins."""
    found: list[SecretMatch] = []
    taken: list[tuple[int, int]] = []
    for rule in SECRET_RULES:
        for m in rule.pattern.finditer(text):
            start, end = m.span(rule.group)
            value = m.group(rule.group)
            if any(s < end and start < e for s, e in taken):
                continue
            if rule.id == "generic-assignment" and (is_placeholder(value) or shannon_entropy(value) < 3.0):
                continue
            found.append(SecretMatch(rule, start, end, value))
            taken.append((start, end))
    return sorted(found, key=lambda s: s.start)


def redact_text(text: str) -> str:
    """Replace every detected secret with a masked token."""
    matches = find_secrets(text)
    if not matches:
        return text
    out: list[str] = []
    cursor = 0
    for m in matches:
        out.append(text[cursor : m.start])
        out.append(f"[REDACTED:{m.rule.id}]")
        cursor = m.end
    out.append(text[cursor:])
    return "".join(out)


_SENSITIVE_KEYS = re.compile(r"(?i)(password|passwd|secret|token|api[_\-]?key|authorization|cookie|private[_\-]?key)")


def redact_obj(obj: Any) -> Any:
    """Deep-redact dicts/lists/strings. Values under sensitive key names are masked entirely."""
    if isinstance(obj, str):
        return redact_text(obj)
    if isinstance(obj, dict):
        return {
            k: ("[REDACTED]" if isinstance(k, str) and _SENSITIVE_KEYS.search(k) and v else redact_obj(v))
            for k, v in obj.items()
        }
    if isinstance(obj, (list, tuple)):
        return [redact_obj(v) for v in obj]
    return obj
