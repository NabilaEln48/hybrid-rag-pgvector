import pytest

from app.chunking import chunk_text

LONG = (
    "Hybrid search combines keyword matching with vector similarity. "
    "Keyword search is precise for exact terms like product codes. "
    "Vector search captures meaning even when the wording differs. "
    "Fusing both rankings usually beats either one alone.\n\n"
    "Chunking splits documents into passages before indexing. "
    "Overlap between chunks keeps context from being lost at boundaries. "
    "Offsets let every chunk point back into the original document. "
    "That makes citations exact instead of approximate."
)


def test_empty_and_whitespace_text_yield_no_chunks():
    assert chunk_text("") == []
    assert chunk_text("   \n\n  ") == []


def test_short_text_is_one_chunk_with_exact_offsets():
    chunks = chunk_text("hello world", chunk_size=800, chunk_overlap=120)
    assert len(chunks) == 1
    assert chunks[0].text == "hello world"
    assert (chunks[0].char_start, chunks[0].char_end) == (0, 11)
    assert chunks[0].position == 0


def test_offsets_always_match_source_slice():
    for chunk in chunk_text(LONG, chunk_size=140, chunk_overlap=30):
        assert LONG[chunk.char_start : chunk.char_end] == chunk.text


def test_chunks_respect_size_limit_and_positions():
    chunks = chunk_text(LONG, chunk_size=140, chunk_overlap=30)
    assert len(chunks) > 2
    assert all(len(c.text) <= 140 for c in chunks)
    assert [c.position for c in chunks] == list(range(len(chunks)))


def test_overlap_shares_text_between_neighbours():
    chunks = chunk_text(LONG, chunk_size=160, chunk_overlap=50)
    for prev, nxt in zip(chunks, chunks[1:]):
        assert nxt.char_start < prev.char_end  # ranges overlap
        shared = LONG[nxt.char_start : prev.char_end]
        assert shared.strip()
        assert shared.strip() in prev.text


def test_zero_overlap_chunks_do_not_overlap():
    chunks = chunk_text(LONG, chunk_size=160, chunk_overlap=0)
    for prev, nxt in zip(chunks, chunks[1:]):
        assert nxt.char_start >= prev.char_end


def test_chunk_ends_prefer_sentence_boundaries():
    chunks = chunk_text(LONG, chunk_size=150, chunk_overlap=20)
    # Every chunk except possibly the last should end at a sentence end.
    assert all(c.text.endswith(".") for c in chunks[:-1])


def test_single_long_token_is_hard_cut():
    text = "x" * 500
    chunks = chunk_text(text, chunk_size=100, chunk_overlap=10)
    assert len(chunks) >= 5
    assert all(len(c.text) <= 100 for c in chunks)
    assert chunks[-1].char_end == 500


def test_invalid_parameters_raise():
    with pytest.raises(ValueError):
        chunk_text("abc", chunk_size=0)
    with pytest.raises(ValueError):
        chunk_text("abc", chunk_size=100, chunk_overlap=100)
    with pytest.raises(ValueError):
        chunk_text("abc", chunk_size=100, chunk_overlap=-1)
