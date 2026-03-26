import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Dict, Iterable, List, Sequence, Tuple


_TOKEN_RE = re.compile(r"[a-zA-ZÀ-ÿ0-9]+|[^\w\s]", re.UNICODE)


def normalize_text(text: str) -> str:
    text = text.strip().lower()
    text = re.sub(r"\s+", " ", text)
    return text


def tokenize_pt(text: str) -> List[str]:
    return _TOKEN_RE.findall(normalize_text(text))


@dataclass
class InjectedInput:
    original_text: str
    tokens: List[str]
    term_mask: List[int]
    matched_terms: List[Tuple[str, str]]
    injected_tokens: List[str]


class BM25TermExtractor:
    def __init__(self, term_entries: Sequence[Dict[str, str]], k1: float = 1.5, b: float = 0.75):
        self.term_entries = list(term_entries)
        self.k1 = k1
        self.b = b
        self.documents = [tokenize_pt(item["pt"]) for item in self.term_entries]
        self.doc_freq = self._build_doc_freq(self.documents)
        self.avgdl = sum(len(doc) for doc in self.documents) / max(len(self.documents), 1)

    @staticmethod
    def _build_doc_freq(documents: Sequence[Sequence[str]]) -> Dict[str, int]:
        freq = defaultdict(int)
        for doc in documents:
            for token in set(doc):
                freq[token] += 1
        return dict(freq)

    def idf(self, token: str) -> float:
        n_docs = len(self.documents)
        df = self.doc_freq.get(token, 0)
        return math.log((n_docs - df + 0.5) / (df + 0.5) + 1.0)

    def score_document(self, query_tokens: Sequence[str], doc_tokens: Sequence[str]) -> float:
        tf = Counter(doc_tokens)
        dl = len(doc_tokens)
        score = 0.0
        for token in query_tokens:
            f = tf.get(token, 0)
            if f == 0:
                continue
            denom = f + self.k1 * (1 - self.b + self.b * dl / max(self.avgdl, 1e-6))
            score += self.idf(token) * (f * (self.k1 + 1)) / denom
        return score

    def extract(self, text: str, top_k: int = 5) -> List[Tuple[Dict[str, str], float]]:
        query_tokens = tokenize_pt(text)
        scores = []
        for entry, doc_tokens in zip(self.term_entries, self.documents):
            score = self.score_document(query_tokens, doc_tokens)
            if score > 0:
                scores.append((entry, score))
        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:top_k]


def inject_terms(text: str, term_entries: Sequence[Dict[str, str]], extractor: BM25TermExtractor) -> InjectedInput:
    normalized = normalize_text(text)
    tokens = tokenize_pt(normalized)
    term_mask = [0] * len(tokens)
    matched_terms: List[Tuple[str, str]] = []

    candidates = extractor.extract(normalized, top_k=8)
    injected_tokens: List[str] = []

    for token in tokens:
        injected_tokens.append(token)

    for entry, _ in candidates:
        pt_term = normalize_text(entry["pt"])
        zh_term = entry["zh"]
        term_tokens = tokenize_pt(pt_term)
        if not term_tokens:
            continue
        for i in range(0, len(tokens) - len(term_tokens) + 1):
            if tokens[i:i + len(term_tokens)] == term_tokens:
                for j in range(i, i + len(term_tokens)):
                    term_mask[j] = 1
                matched_terms.append((pt_term, zh_term))

    if matched_terms:
        injected_tokens = []
        i = 0
        while i < len(tokens):
            matched = None
            for pt_term, zh_term in matched_terms:
                term_tokens = tokenize_pt(pt_term)
                if tokens[i:i + len(term_tokens)] == term_tokens:
                    matched = (pt_term, zh_term, term_tokens)
                    break
            if matched:
                pt_term, _, term_tokens = matched
                injected_tokens.extend(["<term>"] + term_tokens + ["</term>"])
                i += len(term_tokens)
            else:
                injected_tokens.append(tokens[i])
                i += 1

    return InjectedInput(
        original_text=text,
        tokens=tokens,
        term_mask=term_mask,
        matched_terms=matched_terms,
        injected_tokens=injected_tokens,
    )
