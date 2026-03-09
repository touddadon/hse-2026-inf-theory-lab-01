from typing import Sequence, Dict, Optional, List, Tuple
from codinglab.interfaces import Encoder, Decoder
from codinglab.types import SourceChar, BinaryAlphabet
import heapq


class NGramHuffmanCoder(
    Encoder[SourceChar, BinaryAlphabet], Decoder[SourceChar, BinaryAlphabet]
):
    """
    This class implements Huffman coding for blocks of source symbols of length `n`.
    The coder builds a Huffman tree based on probabilities of
    the n‑grams. It then uses this tree to encode a message by splitting it into
    blocks of length `n` and replacing each block with its corresponding binary codeword.
    Decoding reconstructs the original sequence by traversing the tree and discarding padding symbols.

    Attributes:
        n: Block length.
        source_alphabet: Set of allowed source symbols.
        pad_symbol: Special symbol used to pad incomplete final blocks (must not appear in actual data).
        ngram_frequencies: Dictionary mapping each n‑gram to its probability. These are used to build the Huffman tree.
        _code_table: Internal mapping from n‑gram to its Huffman codeword. Built by `_build_code()`.
    """

    def __init__(
        self,
        n: int,
        source_alphabet: Sequence[SourceChar],
        pad_symbol: SourceChar,  # теперь обязательный, без значения по умолчанию
        ngram_frequencies: Optional[Dict[Tuple[SourceChar, ...], float]] = None,
    ) -> None:
        """
        Initialize the n‑gram Huffman coder.

        Args:
            n: Block length (positive integer).
            source_alphabet: Sequence of all possible source symbols.
            pad_symbol: Symbol used to pad incomplete final blocks. Must be distinct from any real symbol.
            ngram_frequencies: Dictionary mapping each n‑gram to probability.
                The frequencies do not need to sum to 1 (they can be raw counts).
                This dictionary determines the set of n‑grams for which codewords are generated.

        Raises:
            TypeError: If `n` is not an integer or is ≤ 0.
            ValueError: If `ngram_frequencies` is `None` or empty.
        """
        if not isinstance(n, int) or n <= 0:
            raise TypeError("n must be a positive integer")
        if ngram_frequencies is None or len(ngram_frequencies) == 0:
            raise ValueError("ngram_frequencies must be provided and non‑empty")

        self.n = n
        self.source_alphabet = set(source_alphabet)
        self.pad_symbol = pad_symbol
        self.ngram_frequencies = ngram_frequencies
        self._code_table: Optional[
            Dict[Tuple[SourceChar, ...], List[BinaryAlphabet]]
        ] = None
        self._build_code()

    def _build_code(self) -> None:
        """
        Build the Huffman code tree from the n‑gram probabilities.

        This method constructs a Huffman tree using a priority queue.
        It then traverses the tree to assign binary codewords to each
        n‑gram and stores the result in `self._code_table`.
        """
        heap: List[HuffmanNode] = []
        for ngram, freq in self.ngram_frequencies.items():
            node = HuffmanNode(freq, value=ngram)
            heapq.heappush(heap, node)
        while len(heap) > 1:
            left = heapq.heappop(heap)
            right = heapq.heappop(heap)
            parent = HuffmanNode(left.freq + right.freq, left=left, right=right)
            heapq.heappush(heap, parent)

        root = heap[0]
        self._code_table = {}
        self._assign_codes(root, [])

    def _assign_codes(self, node: "HuffmanNode", code: List[str]) -> None:
        """
        Recursively traverse the Huffman tree and assign codewords to leaves.

        Args:
            node: Current node in the traversal.
            code: List of bits ('0' or '1') accumulated from the root to this node.
        """
        if node.value is not None:
            assert self._code_table is not None
            self._code_table[node.value] = [BinaryAlphabet(b) for b in code]
        else:
            self._assign_codes(node.left, code + ["0"])
            self._assign_codes(node.right, code + ["1"])

    def encode(self, message: Sequence[SourceChar]) -> Sequence[BinaryAlphabet]:
        """
        Encode a source message by splitting it into n‑grams.

        The message is divided into blocks of length `n`. If the last block is
        shorter than `n`, it is padded with `pad_symbol`. Each block is then
        replaced by its Huffman codeword, and the codewords are concatenated.

        Args:
            message: Sequence of source symbols to encode.

        Returns:
            A sequence of binary symbols (0 and 1) representing the encoded message.

        Raises:
            RuntimeError: If the code table has not been built (should not happen after initialization).
            KeyError: If an n‑gram (possibly after padding) does not appear in the code table.
        """
        if self._code_table is None:
            raise RuntimeError("Code table not built")

        blocks: List[Tuple[SourceChar, ...]] = []
        for i in range(0, len(message), self.n):
            block = tuple(message[i : i + self.n])
            if len(block) < self.n:
                pad_list = [self.pad_symbol] * (self.n - len(block))
                block = block + tuple(pad_list)  # type: ignore[arg-type]
            blocks.append(block)

        result: List[BinaryAlphabet] = []
        for block in blocks:
            result.extend(self._code_table[block])
        return result

    def decode(self, encoded: Sequence[BinaryAlphabet]) -> Sequence[SourceChar]:
        """
        Decode a binary sequence back into the original source message.

        The method reads bits sequentially, matching them against the Huffman
        codewords stored in `self._code_table`. When a complete codeword is found,
        the corresponding n‑gram is retrieved, and any padding symbols are removed.
        The process continues until all bits are consumed.

        Args:
            encoded: Sequence of binary symbols (0 and 1) to decode.

        Returns:
            The reconstructed source message (without padding symbols).

        Raises:
            RuntimeError: If the code table has not been built.
            ValueError: If the encoded sequence does not form a complete set of valid codewords
                (e.g., trailing bits that do not match any prefix).
        """
        if self._code_table is None:
            raise RuntimeError("Code table not built")

        reverse_table: Dict[Tuple[str, ...], Tuple[SourceChar, ...]] = {
            tuple(bit.value for bit in code): ngram
            for ngram, code in self._code_table.items()
        }

        result: List[SourceChar] = []
        current_code: List[str] = []
        for bit in encoded:
            current_code.append(bit.value)
            key = tuple(current_code)
            if key in reverse_table:
                block = reverse_table[key]
                block_without_pad = [sym for sym in block if sym != self.pad_symbol]
                result.extend(block_without_pad)
                current_code = []

        if current_code:
            raise ValueError("Incomplete code at end of encoded sequence")

        return result

    @property
    def code_table(  # type: ignore[override]
        self,
    ) -> Optional[Dict[Tuple[SourceChar, ...], Sequence[BinaryAlphabet]]]:
        """
        Return the mapping from n‑grams to their Huffman codewords.

        Returns:
            A dictionary where keys are n‑grams (tuples of source symbols) and values
            are the corresponding binary codewords as sequences of `BinaryAlphabet`.
            Returns `None` if the code has not been built (should not happen after initialization).
        """
        return self._code_table  # type: ignore[return-value]


class HuffmanNode:
    """
    Simple node class used during Huffman tree construction.

    Attributes:
        freq: Frequency (or probability) associated with the node.
        value: For leaf nodes, the n‑gram (tuple of symbols); for internal nodes, `None`.
        left: Left child node (for internal nodes).
        right: Right child node (for internal nodes).
    """

    def __init__(self, freq: float, value=None, left=None, right=None):
        self.freq = freq
        self.value = value
        self.left = left
        self.right = right

    def __lt__(self, other: "HuffmanNode") -> bool:
        """
        Compare nodes by frequency for the priority queue.
        """
        return self.freq < other.freq
