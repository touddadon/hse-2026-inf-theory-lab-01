import math
from typing import Dict, Sequence, List

from codinglab.encoders.prefix_coder import PrefixEncoderDecoder
from codinglab.types import SourceChar, ChannelChar
from codinglab.encoders.prefix_code_tree import PrefixCodeTree


class ShannonEncoder(PrefixEncoderDecoder[SourceChar, ChannelChar]):
    """
    Shannon encoder-decoder for prefix codes.

    This encoder implements the Shannon coding algorithm, which
    constructs prefix codes based on cumulative probabilities of
    symbols sorted in decreasing order of probability. The code
    length for a symbol with probability p is ceil(-log2(p)).

    Attributes:
        _probabilities: Dictionary mapping source symbols to their probabilities
        _base: The base of the channel alphabet (e.g., 2 for binary)
    """

    def __init__(
        self,
        probabilities: Dict[SourceChar, float],
        channel_alphabet: Sequence[ChannelChar],
    ) -> None:
        """
        Initialize the Shannon encoder with symbol probabilities.

        Args:
            probabilities: Dictionary mapping source symbols to their
                           probabilities (must sum to 1.0)
            channel_alphabet: Sequence of channel symbols for encoding

        Raises:
            ValueError: If probabilities don't sum to approximately 1.0
        """

        prob_sum = sum(probabilities.values())
        if not math.isclose(prob_sum, 1.0, rel_tol=1e-9):
            raise ValueError(f"Probabilities must sum to 1.0, got {prob_sum}")

        self._probabilities = probabilities
        self._base = len(channel_alphabet)

        super().__init__(list(probabilities.keys()), channel_alphabet)

    def _build_prefix_code_tree(self) -> None:
        """Build Shannon prefix code tree."""

        sorted_symbols = sorted(
            self._probabilities.items(),
            key=lambda x: (-x[1], x[0]),
        )

        cumulative = 0.0
        cumulative_probs = []

        for symbol, prob in sorted_symbols:
            cumulative_probs.append((symbol, prob, cumulative))
            cumulative += prob

        self._tree = PrefixCodeTree()

        for symbol, prob, cum_prob in cumulative_probs:
            if prob > 0:
                code_length = math.ceil(-math.log2(prob))
            else:
                code_length = 0

            code = self._float_to_base(cum_prob, self._base, code_length)
            self._tree.insert_code(code, symbol)

    def _float_to_base(self, value: float, base: int, length: int) -> List[ChannelChar]:
        """
        Convert a float in [0,1) to a base-`base` string of given length.

        Args:
            value: Float between 0 and 1
            base: Base of the representation (e.g., 2 for binary)
            length: Number of digits to take

        Returns:
            List of channel symbols of specified length
        """
        if value < 0 or value >= 1:
            raise ValueError(f"Value must be in [0,1), got {value}")

        digits = []
        current = value

        for _ in range(length):
            current *= base
            digit = int(current)
            digits.append(self._channel_alphabet[digit])
            current -= digit

        return digits

    @property
    def expected_code_length(self) -> float:
        """
        Calculate the expected code length.

        Returns:
            Expected number of channel symbols per source symbol,
            weighted by symbol probabilities
        """
        if not self._code_table:
            return 0.0

        total = 0.0
        for symbol, prob in self._probabilities.items():
            if symbol in self._code_table:
                total += prob * len(self._code_table[symbol])
        return total

    @property
    def entropy(self) -> float:
        """
        Calculate the Shannon entropy of the source.

        Returns:
            Shannon entropy in bits (for binary channel)
        """
        h = 0.0
        for prob in self._probabilities.values():
            if prob > 0:
                h -= prob * math.log2(prob)
        return h

    @property
    def coding_efficiency(self) -> float:
        """
        Calculate the coding efficiency.

        Returns:
            Ratio of entropy to expected code length,
            representing how close the code is to optimal
        """
        expected_len = self.expected_code_length
        if expected_len == 0:
            return 0.0
        return self.entropy / expected_len
