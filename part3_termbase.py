import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np


def _stable_hash(value: str) -> int:
    h = 2166136261
    for ch in value:
        h = (h ^ ord(ch)) * 16777619
        h &= 0xFFFFFFFF
    return h


def vectorize_text(text: str, dim: int = 64) -> np.ndarray:
    vec = np.zeros(dim, dtype=np.float32)
    text = text.strip().lower()
    if not text:
        return vec
    grams = [text[i:i + 2] for i in range(max(1, len(text) - 1))]
    for gram in grams:
        idx = _stable_hash(gram) % dim
        vec[idx] += 1.0
    norm = np.linalg.norm(vec)
    if norm > 0:
        vec = vec / norm
    return vec


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    denom = (np.linalg.norm(a) * np.linalg.norm(b)) + 1e-8
    return float(np.dot(a, b) / denom)


def levenshtein_distance(a: str, b: str) -> int:
    a, b = a.lower(), b.lower()
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        curr = [i]
        for j, cb in enumerate(b, start=1):
            insert_cost = curr[j - 1] + 1
            delete_cost = prev[j] + 1
            replace_cost = prev[j - 1] + (ca != cb)
            curr.append(min(insert_cost, delete_cost, replace_cost))
        prev = curr
    return prev[-1]


class LSHIndex:
    def __init__(self, dim: int = 64, bits: int = 16, seed: int = 42):
        self.dim = dim
        self.bits = bits
        rng = np.random.default_rng(seed)
        self.projection_matrix = rng.normal(0, 1, size=(bits, dim)).astype(np.float32)
        self.buckets: Dict[str, List[int]] = defaultdict(list)

    def encode(self, vec: np.ndarray) -> str:
        signs = (self.projection_matrix @ vec) >= 0
        return "".join("1" if s else "0" for s in signs.tolist())

    def build(self, vectors: Sequence[np.ndarray]) -> None:
        self.buckets.clear()
        for idx, vec in enumerate(vectors):
            code = self.encode(vec)
            self.buckets[code].append(idx)

    def query(self, vec: np.ndarray) -> List[int]:
        code = self.encode(vec)
        direct = self.buckets.get(code, [])
        if direct:
            return list(direct)
        # fall back to near buckets with one-bit flip
        results = []
        bits = list(code)
        for i in range(len(bits)):
            flipped = bits.copy()
            flipped[i] = "1" if flipped[i] == "0" else "0"
            results.extend(self.buckets.get("".join(flipped), []))
        return list(dict.fromkeys(results))


class LegalTermBase:
    def __init__(self, entries: Sequence[Dict[str, str]], embedding_dim: int = 64, lsh_bits: int = 16, lsh_seed: int = 42):
        self.entries: List[Dict[str, str]] = list(entries)
        self.embedding_dim = embedding_dim
        self.vectors = [vectorize_text(item["pt"], dim=embedding_dim) for item in self.entries]
        self.quantized_vectors: List[np.ndarray] = []
        self.scales: List[float] = []
        self.index = LSHIndex(dim=embedding_dim, bits=lsh_bits, seed=lsh_seed)
        self.index.build(self.vectors)
        self.quantize()

    @classmethod
    def from_json(cls, path: Path, embedding_dim: int = 64, lsh_bits: int = 16, lsh_seed: int = 42) -> "LegalTermBase":
        with open(path, "r", encoding="utf-8") as f:
            entries = json.load(f)
        return cls(entries, embedding_dim=embedding_dim, lsh_bits=lsh_bits, lsh_seed=lsh_seed)

    def quantize(self) -> None:
        self.quantized_vectors = []
        self.scales = []
        for vec in self.vectors:
            max_abs = float(np.max(np.abs(vec))) if vec.size else 1.0
            scale = max(max_abs / 127.0, 1e-8)
            q = np.clip(np.round(vec / scale), -127, 127).astype(np.int8)
            self.quantized_vectors.append(q)
            self.scales.append(scale)

    def dequantize(self, idx: int) -> np.ndarray:
        return self.quantized_vectors[idx].astype(np.float32) * self.scales[idx]

    def retrieve(self, query_text: str, top_k: int = 5) -> List[Tuple[Dict[str, str], float]]:
        query_vec = vectorize_text(query_text, dim=self.embedding_dim)
        candidate_ids = self.index.query(query_vec)
        if not candidate_ids:
            candidate_ids = list(range(len(self.entries)))
        scored = []
        for idx in candidate_ids:
            score = cosine_similarity(query_vec, self.dequantize(idx))
            scored.append((self.entries[idx], score))
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_k]

    def update_entry(self, pt: str, zh: str, similarity_threshold: float = 0.85, max_edit_distance: int = 2) -> Dict[str, str]:
        pt = pt.strip().lower()
        query_vec = vectorize_text(pt, dim=self.embedding_dim)
        retrieved = self.retrieve(pt, top_k=3)
        for candidate, sim in retrieved:
            edit_dist = levenshtein_distance(pt, candidate["pt"])
            if sim >= similarity_threshold and edit_dist <= max_edit_distance:
                candidate["zh"] = zh
                self._refresh()
                return candidate
        new_entry = {"pt": pt, "zh": zh}
        self.entries.append(new_entry)
        self._refresh()
        return new_entry

    def _refresh(self) -> None:
        self.vectors = [vectorize_text(item["pt"], dim=self.embedding_dim) for item in self.entries]
        self.index.build(self.vectors)
        self.quantize()

    def save(self, path: Path) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.entries, f, ensure_ascii=False, indent=2)
