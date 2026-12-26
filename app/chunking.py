"""Sentence/paragraph-aware text chunking with exact character offsets.

Strategy: slide a window of ``chunk_size`` characters, but snap the end of
each window back to the nearest paragraph break, sentence end, or word
boundary so chunks do not cut mid-sentence when it can be avoided. The next
chunk starts ``chunk_overlap`` characters before the previous chunk ended
(snapped forward to a word boundary), so context is shared across chunks.
Every chunk records ``char_start``/``char_end`` offsets into the original
text, and ``text[char_start:char_end] == chunk.text`` always holds.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Chunk:
    text: str
    position: int
    char_start: int
    char_end: int


def _snap_end(text: str, start: int, target: int) -> int:
    """Snap a proposed chunk end back to a natural boundary."""
    if target >= len(text):
        return len(text)
    floor = start + (target - start) // 2  # never shrink below half the window
    # Prefer paragraph breaks, then sentence ends, then word boundaries.
    for needle, extra in (("\n\n", 0), (". ", 1), ("! ", 1), ("? ", 1), ("\n", 0), (" ", 0)):
        idx = text.rfind(needle, floor, target)
        if idx != -1:
            return idx + extra
    return target  # one very long token: hard cut


def _snap_start(text: str, pos: int, limit: int) -> int:
    """Snap a proposed chunk start forward to just after a space."""
    if pos <= 0:
        return 0
    idx = text.find(" ", pos, limit)
    if idx == -1:
        return pos
    return idx + 1


def chunk_text(text: str, chunk_size: int = 800, chunk_overlap: int = 120) -> list[Chunk]:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if not 0 <= chunk_overlap < chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and < chunk_size")

    chunks: list[Chunk] = []
    n = len(text)
    start = 0
    while start < n:
        # Skip leading whitespace so offsets point at real content.
        while start < n and text[start].isspace():
            start += 1
        if start >= n:
            break
        end = _snap_end(text, start, min(start + chunk_size, n))
        # Trim trailing whitespace from the span, keeping offsets exact.
        trimmed_end = end
        while trimmed_end > start and text[trimmed_end - 1].isspace():
            trimmed_end -= 1
        if trimmed_end > start:
            chunks.append(
                Chunk(
                    text=text[start:trimmed_end],
                    position=len(chunks),
                    char_start=start,
                    char_end=trimmed_end,
                )
            )
        if end >= n:
            break
        next_start = _snap_start(text, max(end - chunk_overlap, start + 1), end)
        # Guarantee forward progress even with pathological overlap.
        start = max(next_start, start + 1)
    return chunks
