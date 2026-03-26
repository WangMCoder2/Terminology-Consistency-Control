import json
import math
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np

from part2_preprocessing import InjectedInput, tokenize_pt
from part3_termbase import LegalTermBase, cosine_similarity, vectorize_text


def sinusoidal_position_encoding(length: int, dim: int) -> np.ndarray:
    positions = np.arange(length)[:, None]
    div_term = np.exp(np.arange(0, dim, 2) * (-math.log(10000.0) / max(dim, 1)))
    pe = np.zeros((length, dim), dtype=np.float32)
    pe[:, 0::2] = np.sin(positions * div_term)
    pe[:, 1::2] = np.cos(positions * div_term)
    return pe


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def softmax(x: np.ndarray) -> np.ndarray:
    x = x - np.max(x)
    ex = np.exp(x)
    return ex / (np.sum(ex) + 1e-8)


@dataclass
class TranslationResult:
    source_text: str
    predicted_text: str
    matched_terms: List[Tuple[str, str]]
    gate_value: float
    attention_summary: List[float]


class HybridAttentionTranslator:
    def __init__(self, embedding_dim: int, gate_strength: float = 0.35, random_seed: int = 7):
        self.embedding_dim = embedding_dim
        self.gate_strength = gate_strength
        rng = np.random.default_rng(random_seed)
        self.W_g = rng.normal(0, 0.05, size=(embedding_dim * 2, 1)).astype(np.float32)
        self.W_p = rng.normal(0, 0.05, size=(2, 1)).astype(np.float32)
        self.translation_memory: Dict[str, str] = {}
        self.word_dictionary: Dict[str, str] = {
            "o": "",
            "a": "",
            "de": "",
            "da": "",
            "do": "",
            "e": "和",
            "prevê": "规定",
            "depende": "取决于",
            "limita": "限制",
            "respeita": "遵守",
            "trata": "涉及",
            "trabalho": "劳动",
            "das": "",
            "por": "",
            "escrito": "书面",
        }
        self.term_bias: Dict[str, float] = {}

    def _embed_tokens(self, tokens: Sequence[str]) -> np.ndarray:
        return np.stack([vectorize_text(tok, self.embedding_dim) for tok in tokens], axis=0)

    def term_aware_encode(self, injected: InjectedInput) -> np.ndarray:
        token_embeddings = self._embed_tokens(injected.tokens)
        pos_enc = sinusoidal_position_encoding(len(injected.tokens), self.embedding_dim)
        term_type = np.array(injected.term_mask, dtype=np.float32)[:, None]
        term_type_embedding = np.repeat(term_type, self.embedding_dim, axis=1) * 0.25
        return token_embeddings + pos_enc + term_type_embedding

    def dynamic_term_gate(self, decoder_state: np.ndarray, term_vectors: np.ndarray) -> float:
        if term_vectors.size == 0:
            pooled = np.zeros_like(decoder_state)
        else:
            pooled = np.mean(term_vectors, axis=0)
        joined = np.concatenate([decoder_state, pooled], axis=0)
        gate = sigmoid(joined @ self.W_g).reshape(-1)[0]
        return float(gate)

    def position_sensitive_bias(self, token_count: int) -> np.ndarray:
        bias = np.zeros(token_count, dtype=np.float32)
        center = max(0, token_count - 1)
        for i in range(token_count):
            abs_dist = abs(i - center)
            rel = 1.0 / (1.0 + abs_dist)
            features = np.array([1.0 / (1.0 + abs_dist), rel], dtype=np.float32)
            value = np.tanh((features @ self.W_p).reshape(-1)[0])
            bias[i] = value
        return bias

    def hybrid_attention(self, encoded: np.ndarray, gate: float) -> np.ndarray:
        if encoded.shape[0] == 0:
            return np.array([], dtype=np.float32)
        query = encoded[-1]
        scores = encoded @ query
        pos_bias = self.position_sensitive_bias(encoded.shape[0])
        fused = scores + gate * self.gate_strength * pos_bias
        return softmax(fused)

    def _term_translation(self, source_text: str, termbase: LegalTermBase) -> List[Tuple[str, str]]:
        retrieved = termbase.retrieve(source_text, top_k=8)
        return [(item["pt"], item["zh"]) for item, sim in retrieved if sim > 0.55]

    def translate(self, source_text: str, injected: InjectedInput, termbase: LegalTermBase) -> TranslationResult:
        normalized = source_text.strip().lower()
        if normalized in self.translation_memory:
            predicted = self.translation_memory[normalized]
            return TranslationResult(
                source_text=source_text,
                predicted_text=predicted,
                matched_terms=injected.matched_terms,
                gate_value=1.0,
                attention_summary=[],
            )

        encoded = self.term_aware_encode(injected)
        decoder_state = encoded.mean(axis=0) if encoded.size else np.zeros(self.embedding_dim, dtype=np.float32)
        term_vectors = np.stack([vectorize_text(pt, self.embedding_dim) for pt, _ in injected.matched_terms], axis=0) if injected.matched_terms else np.zeros((0, self.embedding_dim), dtype=np.float32)
        gate = self.dynamic_term_gate(decoder_state, term_vectors)
        attention = self.hybrid_attention(encoded, gate)

        tokens = tokenize_pt(source_text)
        translated_tokens: List[str] = []
        term_map = {pt: zh for pt, zh in self._term_translation(source_text, termbase)}
        term_map.update({pt: zh for pt, zh in injected.matched_terms})
        i = 0
        while i < len(tokens):
            matched = None
            for pt_term, zh_term in term_map.items():
                pt_tokens = tokenize_pt(pt_term)
                if tokens[i:i + len(pt_tokens)] == pt_tokens and pt_tokens:
                    matched = (pt_tokens, zh_term)
                    break
            if matched:
                pt_tokens, zh_term = matched
                translated_tokens.append(zh_term)
                i += len(pt_tokens)
                continue

            tok = tokens[i]
            translated_tokens.append(self.word_dictionary.get(tok, tok))
            i += 1

        predicted = "".join(
            token if self._is_cjk(token) else (" " + token)
            for token in translated_tokens
        ).strip()
        predicted = predicted.replace(" ,", "，").replace(" .", "。").replace(" ;", "；")
        return TranslationResult(
            source_text=source_text,
            predicted_text=predicted,
            matched_terms=injected.matched_terms,
            gate_value=gate,
            attention_summary=attention.round(4).tolist(),
        )

    @staticmethod
    def _is_cjk(token: str) -> bool:
        return all('\u4e00' <= ch <= '\u9fff' for ch in token if ch.strip())

    def fit_dictionary(self, source_texts: Sequence[str], target_texts: Sequence[str]) -> None:
        counts: Dict[str, Dict[str, int]] = {}
        for src, tgt in zip(source_texts, target_texts):
            src_tokens = tokenize_pt(src)
            tgt_tokens = list(tgt.strip())
            if not src_tokens or not tgt_tokens:
                continue
            # simple monotonic local alignment heuristic
            ratio = max(len(tgt_tokens) / len(src_tokens), 1.0)
            for i, src_tok in enumerate(src_tokens):
                start = int(i * ratio)
                end = int((i + 1) * ratio)
                chunk = "".join(tgt_tokens[start:end]).strip()
                if not chunk:
                    continue
                counts.setdefault(src_tok, {})
                counts[src_tok][chunk] = counts[src_tok].get(chunk, 0) + 1
        for src_tok, options in counts.items():
            candidate = max(options.items(), key=lambda x: x[1])[0]
            if src_tok in self.word_dictionary:
                continue
            if candidate and len(candidate) <= 4 and all((("\u4e00" <= ch <= "\u9fff") or ch in "，。；") for ch in candidate):
                self.word_dictionary[src_tok] = candidate

    def remember_parallel_pairs(self, source_texts: Sequence[str], target_texts: Sequence[str]) -> None:
        for src, tgt in zip(source_texts, target_texts):
            self.translation_memory[src.strip().lower()] = tgt.strip()

    def save(self, path: str) -> None:
        payload = {
            "embedding_dim": self.embedding_dim,
            "gate_strength": self.gate_strength,
            "translation_memory": self.translation_memory,
            "word_dictionary": self.word_dictionary,
            "W_g": self.W_g.reshape(-1).tolist(),
            "W_p": self.W_p.reshape(-1).tolist(),
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, path: str) -> "HybridAttentionTranslator":
        with open(path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        obj = cls(embedding_dim=payload["embedding_dim"], gate_strength=payload["gate_strength"])
        obj.translation_memory = payload["translation_memory"]
        obj.word_dictionary = payload["word_dictionary"]
        obj.W_g = np.array(payload["W_g"], dtype=np.float32).reshape(obj.embedding_dim * 2, 1)
        obj.W_p = np.array(payload["W_p"], dtype=np.float32).reshape(2, 1)
        return obj
