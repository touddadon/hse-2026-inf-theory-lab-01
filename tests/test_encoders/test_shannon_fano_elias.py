import pytest
import math
from collections import OrderedDict

from codinglab.encoders.shannon_fano_elias import ShannonFanoEliasBinaryCoder
from codinglab.types import BinaryAlphabet


class TestShannonFanoEliasCoder:
    """Test suite for ShannonFanoEliasBinaryCoder."""

    def test_initialization_valid_probabilities(self):
        """Test that coder initializes with valid probabilities."""
        probs = OrderedDict([("a", 0.5), ("b", 0.25), ("c", 0.25)])
        coder = ShannonFanoEliasBinaryCoder(probs)
        assert coder._probabilities == probs
        assert coder.source_alphabet == list(probs.keys())
        assert coder.channel_alphabet == [BinaryAlphabet.zero, BinaryAlphabet.one]

    def test_initialization_empty(self):
        """Test that empty probabilities raise ValueError."""
        with pytest.raises(ValueError, match="cannot be empty"):
            ShannonFanoEliasBinaryCoder(OrderedDict())

    def test_initialization_invalid_sum(self):
        """Test that probabilities not summing to 1 raise ValueError."""
        probs = OrderedDict([("a", 0.5), ("b", 0.3)])
        with pytest.raises(ValueError, match="sum to 1.0"):
            ShannonFanoEliasBinaryCoder(probs)

    def test_initialization_non_positive(self):
        """Test that non-positive probabilities raise ValueError."""
        # Zero probability
        probs = OrderedDict([("a", 0.5), ("b", 0.0), ("c", 0.5)])
        with pytest.raises(ValueError, match="must be positive"):
            ShannonFanoEliasBinaryCoder(probs)

        # Negative probability
        probs = OrderedDict([("a", 0.6), ("b", -0.1), ("c", 0.5)])
        with pytest.raises(ValueError, match="must be positive"):
            ShannonFanoEliasBinaryCoder(probs)

    def test_expected_code_length(self):
        """Test expected code length calculation."""
        probs = OrderedDict([("a", 0.5), ("b", 0.25), ("c", 0.25)])
        coder = ShannonFanoEliasBinaryCoder(probs)

        # Theoretical lengths: l = ceil(-log2(p)) + 1
        l_a = math.ceil(-math.log2(0.5)) + 1  # ceil(1)+1 = 1+1=2
        l_b = math.ceil(-math.log2(0.25)) + 1  # ceil(2)+1 = 2+1=3
        l_c = math.ceil(-math.log2(0.25)) + 1  # 3
        expected = 0.5 * l_a + 0.25 * l_b + 0.25 * l_c
        assert math.isclose(coder.expected_code_length, expected, rel_tol=1e-10)

    def test_entropy(self):
        """Test entropy calculation."""
        probs = OrderedDict([("a", 0.5), ("b", 0.25), ("c", 0.25)])
        coder = ShannonFanoEliasBinaryCoder(probs)

        H = -0.5 * math.log2(0.5) - 0.25 * math.log2(0.25) - 0.25 * math.log2(0.25)
        assert math.isclose(coder.entropy, H, rel_tol=1e-10)

    def test_coding_efficiency(self):
        """Test coding efficiency (should be between 0 and 1)."""
        probs = OrderedDict([("a", 0.6), ("b", 0.4)])
        coder = ShannonFanoEliasBinaryCoder(probs)

        efficiency = coder.coding_efficiency
        assert 0 < efficiency <= 1.0
