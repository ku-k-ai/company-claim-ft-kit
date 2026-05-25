from __future__ import annotations

import re
from typing import Iterable, List, Sequence


_SPACE_RE = re.compile(r"\s+")
_CLAIM_NO_RE = re.compile(r"【\s*請求項\s*\d+\s*】")


def normalize_claim(text: str, keep_claim_marker: bool = True) -> str:
    if text is None:
        return ""
    s = str(text).replace("\u3000", " ")
    s = s.replace("\r", "\n")
    s = _SPACE_RE.sub(" ", s).strip()
    if not keep_claim_marker:
        s = _CLAIM_NO_RE.sub("", s).strip()
    return s


def truncate_text(text: str, max_chars: int = 4000) -> str:
    text = normalize_claim(text)
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 20] + "...<TRUNCATED>"


def unique_preserve_order(items: Iterable[str], max_items: int | None = None) -> List[str]:
    seen = set()
    out: List[str] = []
    for x in items:
        x = str(x).strip()
        if not x or x in seen:
            continue
        seen.add(x)
        out.append(x)
        if max_items is not None and len(out) >= max_items:
            break
    return out


def sentence_like_spans(text: str, window: int = 60) -> List[str]:
    # Patent claims are often one long sentence. Split softly by Japanese punctuation and semicolons.
    text = normalize_claim(text)
    parts = re.split(r"(?<=[。；;])", text)
    out: List[str] = []
    for p in parts:
        p = p.strip()
        if not p:
            continue
        if len(p) <= window * 2:
            out.append(p)
        else:
            for i in range(0, len(p), window * 2):
                out.append(p[i : i + window * 2])
    return out


def snippets_around_terms(text: str, terms: Sequence[str], context_chars: int = 36, max_snippets: int = 6) -> List[str]:
    text = normalize_claim(text)
    snippets: List[str] = []
    lowered = text.lower()
    for term in terms:
        t = str(term).strip()
        if not t:
            continue
        idx = lowered.find(t.lower())
        if idx < 0:
            continue
        start = max(0, idx - context_chars)
        end = min(len(text), idx + len(t) + context_chars)
        snippet = text[start:end]
        if start > 0:
            snippet = "…" + snippet
        if end < len(text):
            snippet = snippet + "…"
        snippets.append(snippet)
        if len(snippets) >= max_snippets:
            break
    return unique_preserve_order(snippets, max_snippets)
