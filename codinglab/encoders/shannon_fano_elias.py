from collections import OrderedDict
from math import ceil, log2
from typing import Dict

from codinglab.encoders.prefix_coder import PrefixEncoderDecoder
from codinglab.types import SourceChar, BinaryAlphabet
from codinglab.encoders.prefix_code_tree import PrefixCodeTree


class ShannonFanoEliasBinaryCoder(PrefixEncoderDecoder[SourceChar, BinaryAlphabet]):
    """
    Shannon-Fano-Elias Coder for prefix codes.

    This coder implements the Shannon-Fano-Elias coding algorithm, which
    constructs prefix codes based on the cumulative distribution function.
    For each symbol x with probability p(x), the code length is:
    l(x) = -⌈log₂(p(x))⌉ + 1
    The code is the binary representation of the modified cumulative
    probability F̄(x) = Σ_{a<x} p(a) + p(x)/2, truncated to l(x) bits.

    The class inherits from `PrefixEncoderDecoder`, which provides
    `encode` and `decode` methods. The actual code construction is done by
    implementing `_build_prefix_code_tree`, which builds a prefix code tree
    from the given symbol probabilities. The base class then automatically
    generates the code table from the tree.

    Attributes:
        _probabilities: Ordered dictionary mapping source symbols to their probabilities
        _cumulative_probs: Dictionary mapping symbols to their cumulative probabilities
        _modified_cumulative: Dictionary mapping symbols to their modified cumulative F̄(x)
        _tree: The prefix code tree used for decoding.
        _code_table: Mapping from source symbols to their codewords.
    """

    def __init__(
        self,
        probabilities: OrderedDict[SourceChar, float],
    ) -> None:
        """
        Initialize the Shannon‑Fano‑Elias encoder with symbol probabilities.

        The probabilities must be provided in lexicographic order of the source
        symbols.

        Args:
            probabilities: Ordered dictionary mapping source symbols to their
                           probabilities (must sum to 1.0). The order determines
                           the cumulative probability calculation.
        Raises:
            ValueError: If the probabilities dictionary is empty.
            ValueError: If the probabilities do not sum to approximately 1.0
            or any probability is non‑positive.
        """
        if not probabilities:
            raise ValueError("Probabilities dictionary cannot be empty")

        total = 0.0
        for sym, p in probabilities.items():
            if p <= 0:
                raise ValueError(f"Probability for {sym} must be positive, got {p}")
            total += p

        if abs(total - 1.0) > 1e-10:
            raise ValueError(f"Probabilities must sum to 1.0, got {total}")

        self._probabilities = probabilities
        source_alphabet = list(probabilities.keys())
        channel_alphabet = [BinaryAlphabet.zero, BinaryAlphabet.one]

        super().__init__(source_alphabet, channel_alphabet)

    def _build_prefix_code_tree(self) -> None:
        """
        Build the prefix code tree using the Shannon‑Fano‑Elias algorithm.

        For each symbol in the order given by `_probabilities`:
        1. Compute the function of distribution `F(x)` as the sum of probabilities of
           all symbols preceding `x`.
        2. Compute the modified distribution function `F̄(x) = F(x) + p(x)/2`.
        3. Determine the code length `l(x) = -⌈log₂(p(x))⌉ + 1`.
        4. Obtain the binary expansion of `F̄(x)` to `l(x)` bits by repeatedly
           multiplying by 2 and recording integer parts.
        5. Convert the resulting bit string to a list of `BinaryAlphabet` values
           and insert it into the prefix code tree.
        """

        cum = 0.0
        self._cumulative_probs: Dict[SourceChar, float] = {}
        self._modified_cumulative: Dict[SourceChar, float] = {}
        self._tree = PrefixCodeTree()

        for sym, prob in self._probabilities.items():
            self._cumulative_probs[sym] = cum
            modified = cum + prob / 2.0
            self._modified_cumulative[sym] = modified
            length = ceil(-log2(prob)) + 1

            bits = []
            value = modified
            for _ in range(length):
                value *= 2
                if value >= 1.0:
                    bits.append("1")
                    value -= 1.0
                else:
                    bits.append("0")

            code = [BinaryAlphabet(b) for b in bits]
            self._tree.insert_code(code, sym)
            cum += prob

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
                h -= prob * log2(prob)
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
