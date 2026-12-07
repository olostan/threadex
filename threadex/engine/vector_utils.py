"""High-performance vector and Hamming distance utilities."""

import numpy as np

POPCNT_TABLE = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def compute_hamming_distances(query_bytes: bytes, candidate_matrix: np.ndarray) -> np.ndarray:
    """Computes exact Hamming distance between a 48-byte query vector and an (N, 48) matrix."""
    query_arr = np.frombuffer(query_bytes, dtype=np.uint8)
    xor_bytes = np.bitwise_xor(candidate_matrix, query_arr)
    return POPCNT_TABLE[xor_bytes].sum(axis=1)


def hamming_to_similarity(distances: np.ndarray, total_bits: int = 384) -> np.ndarray:
    """Converts Hamming distance into percentage semantic similarity [0.0, 1.0]."""
    return 1.0 - (distances / float(total_bits))
