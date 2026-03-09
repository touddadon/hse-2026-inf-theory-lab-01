import math
import heapq
from dataclasses import dataclass
from typing import Dict

from codinglab.encoders.prefix_coder import PrefixEncoderDecoder
from codinglab.types import SourceChar, BinaryAlphabet
from codinglab.encoders.prefix_code_tree import PrefixCodeTree, TreeNode


@dataclass
class HuffmanNode(TreeNode[BinaryAlphabet, SourceChar]):
    """Node in the Huffman tree during construction."""

    freq: float

    def __lt__(self, other: "HuffmanNode") -> bool:
        return self.freq < other.freq


class BinaryHuffmanEncoder(PrefixEncoderDecoder[SourceChar, BinaryAlphabet]):
    """
    Huffman encoder-decoder for optimal prefix codes.

    This encoder implements the Huffman coding algorithm, which constructs
    an optimal prefix code for a given set of symbol frequencies. More
    frequent symbols get shorter codes, minimizing the expected code length.

    Attributes:
        _frequencies: Dictionary mapping source symbols to their frequencies
    """

    def __init__(self, frequencies: Dict[SourceChar, float]) -> None:
        """
        Initialize the Huffman encoder with symbol frequencies.

        Args:
            frequencies: Dictionary mapping source symbols to their
                        frequencies (or probabilities)

        Raises:
            ValueError: If frequencies don't sum to approximately 1.0
        """

        total = sum(frequencies.values())
        if not math.isclose(total, 1.0, rel_tol=1e-9):
            raise ValueError(f"Frequencies must sum to 1.0, got {total}")

        self._frequencies = frequencies
        """Dictionary mapping source symbols to their frequencies."""

        super().__init__(
            list(frequencies.keys()), [BinaryAlphabet.zero, BinaryAlphabet.one]
        )

    def _build_prefix_code_tree(self) -> None:
        """Build Huffman tree using the priority queue algorithm."""

        heap: list[HuffmanNode] = []
        for symbol, freq in self._frequencies.items():
            node = HuffmanNode(freq=freq, value=symbol, children={})
            heapq.heappush(heap, node)

        while len(heap) > 1:
            left = heapq.heappop(heap)
            right = heapq.heappop(heap)
            parent = HuffmanNode(
                freq=left.freq + right.freq,
                value=None,
                children={BinaryAlphabet.zero: left, BinaryAlphabet.one: right},
            )
            heapq.heappush(heap, parent)

        if heap:
            self._tree = PrefixCodeTree(root=heap[0])
        else:
            self._tree = PrefixCodeTree()

    @property
    def expected_code_length(self) -> float:
        """
        Calculate the expected code length.

        Returns:
            Expected number of channel symbols per source symbol,
            weighted by symbol frequencies
        """
        if not self._code_table:
            return 0.0

        total = 0.0
        for symbol, freq in self._frequencies.items():
            if symbol in self._code_table:
                total += freq * len(self._code_table[symbol])
        return total

    @property
    def entropy(self) -> float:
        """
        Calculate the Shannon entropy of the source.

        Returns:
            Shannon entropy in bits (for binary channel)
        """
        h = 0.0
        for freq in self._frequencies.values():
            if freq > 0:
                h -= freq * math.log2(freq)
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
