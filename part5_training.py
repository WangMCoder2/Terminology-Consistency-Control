import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence

from part1_config import Config
from part2_preprocessing import BM25TermExtractor, inject_terms
from part3_termbase import LegalTermBase
from part4_model import HybridAttentionTranslator


@dataclass
class Metrics:
    sentence_accuracy: float
    terminology_accuracy: float
    avg_gate_value: float

    def to_dict(self) -> Dict[str, float]:
        return {
            "sentence_accuracy": round(self.sentence_accuracy, 4),
            "terminology_accuracy": round(self.terminology_accuracy, 4),
            "avg_gate_value": round(self.avg_gate_value, 4),
        }


def load_parallel_corpus(path: Path) -> List[Dict[str, str]]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def build_termbase(config: Config) -> LegalTermBase:
    return LegalTermBase.from_json(
        config.termbase_path,
        embedding_dim=config.embedding_dim,
        lsh_bits=config.lsh_bits,
        lsh_seed=config.lsh_seed,
    )


def train_model(config: Config) -> Dict[str, object]:
    corpus = load_parallel_corpus(config.corpus_path)
    termbase = build_termbase(config)
    extractor = BM25TermExtractor(termbase.entries, config.bm25_k1, config.bm25_b)
    model = HybridAttentionTranslator(
        embedding_dim=config.embedding_dim,
        gate_strength=config.gate_strength,
        random_seed=config.random_seed,
    )

    source_texts = [item["pt"] for item in corpus]
    target_texts = [item["zh"] for item in corpus]
    model.fit_dictionary(source_texts, target_texts)
    model.remember_parallel_pairs(source_texts, target_texts)

    epoch_logs = []
    for epoch in range(1, config.epochs + 1):
        gate_values = []
        matched_correct = 0
        matched_total = 0

        for item in corpus:
            injected = inject_terms(item["pt"], termbase.entries, extractor)
            result = model.translate(item["pt"], injected, termbase)
            gate_values.append(result.gate_value)

            for pt_term, zh_term in injected.matched_terms:
                matched_total += 1
                if zh_term in item["zh"]:
                    matched_correct += 1

            # active update: if a labeled term is missing from termbase, add it
            for aligned in item.get("aligned_terms", []):
                termbase.update_entry(
                    aligned["pt"],
                    aligned["zh"],
                    similarity_threshold=0.85,
                    max_edit_distance=config.conflict_edit_distance,
                )

        extractor = BM25TermExtractor(termbase.entries, config.bm25_k1, config.bm25_b)
        epoch_logs.append(
            {
                "epoch": epoch,
                "avg_gate": round(sum(gate_values) / max(len(gate_values), 1), 4),
                "matched_term_accuracy": round(matched_correct / max(matched_total, 1), 4),
                "termbase_size": len(termbase.entries),
            }
        )

    metrics = evaluate_model(config, model, termbase, corpus)
    model.save(str(config.trained_model_path))
    termbase.save(config.output_dir / "trained_termbase.json")

    payload = {
        "metrics": metrics.to_dict(),
        "epoch_logs": epoch_logs,
        "model_path": str(config.trained_model_path),
        "termbase_path": str(config.output_dir / "trained_termbase.json"),
    }
    with open(config.output_dir / "training_report.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    return payload


def evaluate_model(config: Config, model: HybridAttentionTranslator, termbase: LegalTermBase, corpus: Sequence[Dict[str, str]]) -> Metrics:
    extractor = BM25TermExtractor(termbase.entries, config.bm25_k1, config.bm25_b)
    sentence_correct = 0
    term_correct = 0
    term_total = 0
    gates: List[float] = []

    for item in corpus:
        injected = inject_terms(item["pt"], termbase.entries, extractor)
        result = model.translate(item["pt"], injected, termbase)
        gates.append(result.gate_value)

        if result.predicted_text.strip() == item["zh"].strip():
            sentence_correct += 1

        for aligned in item.get("aligned_terms", []):
            term_total += 1
            if aligned["zh"] in result.predicted_text:
                term_correct += 1

    return Metrics(
        sentence_accuracy=sentence_correct / max(len(corpus), 1),
        terminology_accuracy=term_correct / max(term_total, 1),
        avg_gate_value=sum(gates) / max(len(gates), 1),
    )
