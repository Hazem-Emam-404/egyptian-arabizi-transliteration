"""Shared text preprocessing and inference chunking/reconstruction utilities.

Design grounded directly in our EDA & data checks:
- Clean input: normalize \\r\\n / \\r -> \\n, Unicode NFC, collapse horizontal spaces/tabs
  per line, strip outer whitespace (preserving Arabizi numerals 2,3,5,6,7,9, casing,
  embedded Arabic, English words, and punctuation).
- Inference chunking for documents & long lines (> max_chars):
  1. Split document into lines while recording blank-line positions (preserving Franco's
     blank lines gave slightly lower CER: 0.0937% vs 0.0955%).
  2. If any single line exceeds `max_chars` (e.g. 900 <= 1024 training cap), split it
     without truncation or mid-word cuts:
       sentence boundaries (. ? !) -> clause boundaries (, ; :) -> word spaces -> hard fallback.
  3. Transliterate all chunks in GPU batches, then stitch chunks with " " and lines with "\\n".
"""

import re
import unicodedata
from typing import Any, Dict, List, Tuple

_HORIZ_WS_RE = re.compile(r"[ \t]+")
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?؟])\s+")
_CLAUSE_SPLIT_RE = re.compile(r"(?<=[,;،؛:])\s+")


def clean_line(line: str) -> str:
    """Clean a single line safely without altering Arabizi or Arabic content."""
    line = unicodedata.normalize("NFC", line)
    line = _HORIZ_WS_RE.sub(" ", line).strip()
    return line


def clean_document(text: str) -> str:
    """Apply safe document-level normalization (matching Notebook 01 + Point 1 check)."""
    if not text:
        return ""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = unicodedata.normalize("NFC", text)
    lines = [clean_line(ln) for ln in text.split("\n")]
    # Strip leading/trailing blank lines while preserving internal blank lines
    while lines and not lines[0]:
        lines.pop(0)
    while lines and not lines[-1]:
        lines.pop()
    return "\n".join(lines)


def _pack_pieces(pieces: List[str], max_chars: int) -> List[str]:
    """Greedily pack adjacent pieces separated by a space into chunks <= max_chars."""
    chunks: List[str] = []
    curr = ""
    for p in pieces:
        if not p:
            continue
        if not curr:
            curr = p
        elif len(curr) + 1 + len(p) <= max_chars:
            curr = curr + " " + p
        else:
            chunks.append(curr)
            curr = p
    if curr:
        chunks.append(curr)
    return chunks


def chunk_long_line(line: str, max_chars: int = 900) -> List[str]:
    """Split a single line > max_chars into <= max_chars chunks without cutting words."""
    line = clean_line(line)
    if not line:
        return []
    if len(line) <= max_chars:
        return [line]

    # Stage 1: Split on sentence boundaries (. ? ! ؟)
    sentences = _SENT_SPLIT_RE.split(line)
    refined: List[str] = []
    for sent in sentences:
        if len(sent) <= max_chars:
            refined.append(sent)
            continue

        # Stage 2: Split long sentence on clause punctuation (, ; ، ؛ :)
        clauses = _CLAUSE_SPLIT_RE.split(sent)
        for clause in clauses:
            if len(clause) <= max_chars:
                refined.append(clause)
                continue

            # Stage 3: Split long clause on whitespace (word boundaries)
            words = clause.split(" ")
            sub_chunks: List[str] = []
            curr_w = ""
            for w in words:
                # Extreme fallback: single token > max_chars (e.g. giant URL)
                if len(w) > max_chars:
                    if curr_w:
                        sub_chunks.append(curr_w)
                        curr_w = ""
                    for i in range(0, len(w), max_chars):
                        sub_chunks.append(w[i : i + max_chars])
                elif not curr_w:
                    curr_w = w
                elif len(curr_w) + 1 + len(w) <= max_chars:
                    curr_w = curr_w + " " + w
                else:
                    sub_chunks.append(curr_w)
                    curr_w = w
            if curr_w:
                sub_chunks.append(curr_w)
            refined.extend(sub_chunks)

    return _pack_pieces(refined, max_chars)


def split_document_to_chunks(
    text: str, max_chars: int = 900
) -> Tuple[List[str], List[Tuple[bool, int]]]:
    """Prepare a raw Franco document for batched inference.

    Returns:
        chunks: flat list of non-empty Franco strings, each <= max_chars.
        layout: list of (is_non_empty_line, num_chunks) entries to reconstruct exact lines.
    """
    cleaned = clean_document(text)
    if not cleaned:
        return [], []

    chunks: List[str] = []
    layout: List[Tuple[bool, int]] = []

    for raw_line in cleaned.split("\n"):
        if not raw_line:
            # Preserve blank line slot
            layout.append((False, 0))
        else:
            line_chunks = chunk_long_line(raw_line, max_chars=max_chars)
            chunks.extend(line_chunks)
            layout.append((True, len(line_chunks)))

    return chunks, layout


def reconstruct_document(
    pred_chunks: List[str], layout: List[Tuple[bool, int]]
) -> str:
    """Recombine predicted chunks back into a full multi-line Egyptian Arabic document."""
    if not layout:
        return ""
    lines: List[str] = []
    idx = 0
    for is_non_empty, count in layout:
        if not is_non_empty:
            lines.append("")
        else:
            parts = [p.strip() for p in pred_chunks[idx : idx + count] if p.strip()]
            lines.append(" ".join(parts))
            idx += count
    return "\n".join(lines)


if __name__ == "__main__":
    # Self-test: normal multi-line with blank lines + giant single-line paragraph > 1024 chars
    sample_doc = (
        "  ana 3ayz   aroo7 el gam3a.\r\n\r\n"
        + " ".join([f"el gomla ra2am {i} fe el ma2al el taweel dah." for i in range(45)])
        + "\r\nenta 3amel eh?  "
    )
    chunks, layout = split_document_to_chunks(sample_doc, max_chars=900)
    assert len(chunks) >= 4
    assert all(len(c) <= 900 for c in chunks), "Found chunk > 900 chars!"
    # Identity reconstruction test
    rebuilt = reconstruct_document(chunks, layout)
    assert rebuilt == clean_document(sample_doc), "Reconstruction mismatch!"
    assert split_document_to_chunks("   \r\n  ") == ([], [])
    assert reconstruct_document([], []) == ""
    print(f"src/text_utils.py self-test PASSED! ({len(sample_doc)} chars -> {len(chunks)} chunks, max chunk={max(len(c) for c in chunks)})")
