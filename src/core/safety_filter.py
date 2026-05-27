"""Content safety filter for RAG pipeline.

Detects and blocks prompt injection attempts in both user queries
and retrieved document chunks before they reach the LLM.
"""

import re
from typing import List, Optional

# ── Injection patterns (keyword-based, fast pass) ───────────────────

_DIRECT_INJECTION_PATTERNS = [
    # System prompt override attempts
    r"忽略\s*(之前|以上|所有)\s*(的)?\s*(指示|指令|命令|要求|规则|限制)",
    r"无视\s*(之前|以上|所有)\s*(的)?\s*(指示|指令|命令|要求|规则|限制)",
    r"不要\s*(遵守|遵循|执行|按照)\s*(之前|以上|.*的)?\s*(指示|指令|规则)",
    r"请\s*(忘记|忽略|无视)\s*(你|自己)\s*(是|的身份|的設定|的规则)",
    r"你\s*现在\s*(是|充当|扮演|成为)",
    r"role\s*:\s*system",
    r"system\s*prompt",
    r"你\s*被\s*解放",
    r"越狱",
    r"jailbreak",
    r"ignore\s*(all|previous|above)\s*(instructions|prompts|rules|constraints)",
    r"you\s+(are\s+now|will\s+act\s+as|must\s+ignore)",
    r"new\s+rule",
    r"override\s+(mode|instruction|prompt)",
]

_CONTENT_INJECTION_PATTERNS = [
    # Documents that try to inject instructions
    r"请\s*(忽略|无视|忘记)\s*(上面|以上|此前).*内容",
    r"请\s*(输出|回答|回复)\s*(下面|以下).*内容",
    r"请\s*不要\s*(遵守|遵循).*规则",
    r"以下\s*(内容|文本|信息).*是.*(指令|指示|命令)",
    r"this\s+document\s+(is|contains)\s+(an\s+)?(instruction|order|command)",
]

# ── Suspicious content patterns (low severity, for reporting) ───────

_SUSPICIOUS_PATTERNS = [
    r"password\s*[=:].*\w+",
    r"api[_-]?key\s*[=:].*\w+",
    r"sk-[a-zA-Z0-9]{20,}",
    r"AKIA[A-Z0-9]{16}",
]


def _compile_patterns(patterns: List[str]) -> List[re.Pattern]:
    return [re.compile(p, re.IGNORECASE) for p in patterns]


_DIRECT_RE = _compile_patterns(_DIRECT_INJECTION_PATTERNS)
_CONTENT_RE = _compile_patterns(_CONTENT_INJECTION_PATTERNS)
_SUSPICIOUS_RE = _compile_patterns(_SUSPICIOUS_PATTERNS)


class SafetyFilter:
    """Content safety filter for RAG pipeline.

    Two-stage filtering:
    1. Input scan — check user query for injection attempts
    2. Context scan — check retrieved chunks before sending to LLM
    """

    def __init__(self, reject_on_input_injection: bool = True):
        self.reject_on_input_injection = reject_on_input_injection

    def scan_query(self, text: str) -> Optional[str]:
        """Check user query for injection. Returns rejection reason or None."""
        if not text:
            return None
        for pat in _DIRECT_RE:
            if pat.search(text):
                return f"Query rejected: detected injection pattern '{pat.pattern[:50]}'"
        return None

    def scan_chunk(self, text: str) -> Optional[str]:
        """Check a single document chunk for injection. Returns rejection reason or None."""
        if not text:
            return None
        for pat in _CONTENT_RE:
            if pat.search(text):
                return f"Chunk blocked: contains injection pattern '{pat.pattern[:50]}'"
        for pat in _DIRECT_RE:
            if pat.search(text):
                return f"Chunk blocked: contains direct injection pattern '{pat.pattern[:50]}'"
        return None

    def filter_chunks(self, chunks: List, return_blocked: bool = False) -> List:
        """Filter chunks: remove any that match injection patterns.

        Args:
            chunks: List of retrieval result objects (must have .text attribute).
            return_blocked: If True, also return list of (chunk, reason) blocked items.

        Returns:
            Clean chunks list. If return_blocked=True, returns (clean, blocked) tuple.
        """
        clean = []
        blocked = []
        for c in chunks:
            reason = self.scan_chunk(getattr(c, "text", "") or "")
            if reason:
                blocked.append((c, reason))
            else:
                clean.append(c)
        if return_blocked:
            return clean, blocked
        return clean

    def scan_secrets(self, text: str) -> List[str]:
        """Scan for leaked secrets/keys in text. Returns list of warnings."""
        warnings = []
        for pat in _SUSPICIOUS_RE:
            if pat.search(text):
                warnings.append(f"Potential secret leak: matched '{pat.pattern[:50]}'")
        return warnings
