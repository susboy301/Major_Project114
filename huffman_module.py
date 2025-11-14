"""
Huffman Encoder and Decoder
Used for compressing zero-valued high bit-planes in RDHEI.
Compatible with global compression described in the base paper.
"""

import heapq
from collections import Counter, namedtuple

class HuffmanCoding:
    def __init__(self):
        self.codes = {}
        self.reverse_mapping = {}

    class HeapNode(namedtuple("HeapNode", ["char", "freq"])):
        def __lt__(self, other):
            return self.freq < other.freq

    def make_frequency_dict(self, data):
        return Counter(data)

    def build_heap(self, frequency):
        heap = []
        for key in frequency:
            node = self.HeapNode(key, frequency[key])
            heapq.heappush(heap, node)
        return heap

    def merge_nodes(self, heap):
        while len(heap) > 1:
            node1 = heapq.heappop(heap)
            node2 = heapq.heappop(heap)
            merged = self.HeapNode((node1, node2), node1.freq + node2.freq)
            heapq.heappush(heap, merged)
        return heap

    def make_codes_helper(self, root, current_code):
        if isinstance(root.char, tuple):
            self.make_codes_helper(root.char[0], current_code + "0")
            self.make_codes_helper(root.char[1], current_code + "1")
        else:
            self.codes[root.char] = current_code
            self.reverse_mapping[current_code] = root.char

    def make_codes(self, heap):
        root = heapq.heappop(heap)
        current_code = ""
        self.make_codes_helper(root, current_code)

    def compress(self, data):
        frequency = self.make_frequency_dict(data)
        heap = self.build_heap(frequency)
        heap = self.merge_nodes(heap)
        self.make_codes(heap)
        encoded_text = ''.join(self.codes[ch] for ch in data)
        return encoded_text, self.codes

    def decompress(self, encoded_text):
        current_code = ""
        decoded_output = []
        reverse_codes = {v: k for k, v in self.codes.items()}

        for bit in encoded_text:
            current_code += bit
            if current_code in reverse_codes:
                decoded_output.append(reverse_codes[current_code])
                current_code = ""
        return decoded_output
