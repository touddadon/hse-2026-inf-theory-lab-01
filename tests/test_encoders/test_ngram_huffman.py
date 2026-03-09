import pytest
from codinglab.encoders.ngram_huffman import NGramHuffmanCoder


class TestNGramHuffmanCoder:
    """Test suite for NGramHuffmanCoder."""

    def test_initialization_valid(self):
        """Test that coder initializes with valid parameters."""
        n = 2
        source_alphabet = ["a", "b", "c"]
        pad = "<PAD>"
        freq = {("a", "b"): 10, ("a", "c"): 5, ("b", "c"): 3}
        coder = NGramHuffmanCoder(n, source_alphabet, pad, freq)

        assert coder.n == n
        assert coder.source_alphabet == set(source_alphabet)
        assert coder.pad_symbol == pad
        assert coder.ngram_frequencies == freq
        assert coder.code_table is not None

    def test_initialization_empty_frequencies(self):
        """Test that empty frequencies raise ValueError."""
        n = 2
        source_alphabet = ["a", "b"]
        pad = "<PAD>"
        with pytest.raises(ValueError, match="non‑empty"):
            NGramHuffmanCoder(n, source_alphabet, pad, {})

    def test_initialization_n_non_positive(self):
        """Test that non-positive n raises TypeError."""
        source_alphabet = ["a", "b"]
        pad = "<PAD>"
        freq = {("a", "b"): 10}
        with pytest.raises(TypeError, match="positive integer"):
            NGramHuffmanCoder(0, source_alphabet, pad, freq)
        with pytest.raises(TypeError, match="positive integer"):
            NGramHuffmanCoder(-1, source_alphabet, pad, freq)

    def test_encode_decode_simple(self):
        """Test encoding and decoding for a simple sequence."""
        n = 2
        source_alphabet = ["a", "b"]
        pad = "<PAD>"
        freq = {("a", "b"): 10, ("b", "a"): 10}
        coder = NGramHuffmanCoder(n, source_alphabet, pad, freq)

        seq = ["a", "b", "b", "a"]
        encoded = coder.encode(seq)
        decoded = coder.decode(encoded)
        assert decoded == seq

    def test_encode_decode_empty_sequence(self):
        """Test encoding and decoding of empty sequence."""
        n = 2
        source_alphabet = ["a", "b"]
        pad = "<PAD>"
        freq = {("a", "b"): 10}
        coder = NGramHuffmanCoder(n, source_alphabet, pad, freq)

        seq = []
        encoded = coder.encode(seq)
        assert encoded == []
        decoded = coder.decode(encoded)
        assert decoded == []
