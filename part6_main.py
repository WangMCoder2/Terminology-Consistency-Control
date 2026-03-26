import argparse
import json
from pathlib import Path

from part1_config import Config
from part2_preprocessing import BM25TermExtractor, inject_terms
from part3_termbase import LegalTermBase
from part4_model import HybridAttentionTranslator
from part5_training import build_termbase, load_parallel_corpus, train_model


def run_demo(config: Config) -> None:
    training_payload = train_model(config)

    termbase = LegalTermBase.from_json(
        config.output_dir / "trained_termbase.json",
        embedding_dim=config.embedding_dim,
        lsh_bits=config.lsh_bits,
        lsh_seed=config.lsh_seed,
    )
    model = HybridAttentionTranslator.load(str(config.trained_model_path))
    extractor = BM25TermExtractor(termbase.entries, config.bm25_k1, config.bm25_b)

    demo_sentences = [
        "a cláusula de força maior limita a indenização",
        "o contrato prevê jurisdição e notificação por escrito",
        "o subcontrato trata da propriedade intelectual e da confidencialidade",
    ]

    outputs = []
    for sent in demo_sentences:
        injected = inject_terms(sent, termbase.entries, extractor)
        result = model.translate(sent, injected, termbase)
        outputs.append(
            {
                "source": sent,
                "prediction": result.predicted_text,
                "matched_terms": result.matched_terms,
                "gate_value": round(result.gate_value, 4),
                "attention_summary": result.attention_summary,
            }
        )

    payload = {
        "training_summary": training_payload,
        "demo_predictions": outputs,
    }
    with open(config.demo_output_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    print("Demo finished.")
    print(json.dumps(payload, ensure_ascii=False, indent=2))


def translate_single(config: Config, sentence: str) -> None:
    trained_model = config.trained_model_path
    trained_termbase = config.output_dir / "trained_termbase.json"
    if not trained_model.exists() or not trained_termbase.exists():
        print("No trained model found. Training first...")
        train_model(config)

    model = HybridAttentionTranslator.load(str(trained_model))
    termbase = LegalTermBase.from_json(
        trained_termbase,
        embedding_dim=config.embedding_dim,
        lsh_bits=config.lsh_bits,
        lsh_seed=config.lsh_seed,
    )
    extractor = BM25TermExtractor(termbase.entries, config.bm25_k1, config.bm25_b)
    injected = inject_terms(sentence, termbase.entries, extractor)
    result = model.translate(sentence, injected, termbase)

    payload = {
        "source": sentence,
        "prediction": result.predicted_text,
        "matched_terms": result.matched_terms,
        "gate_value": round(result.gate_value, 4),
        "attention_summary": result.attention_summary,
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))


def build_only(config: Config) -> None:
    termbase = build_termbase(config)
    save_path = config.output_dir / "raw_termbase_copy.json"
    termbase.save(save_path)
    print(f"Termbase built and saved to: {save_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Six-part legal NMT research prototype")
    parser.add_argument("--demo", action="store_true", help="Run end-to-end demo")
    parser.add_argument("--build-termbase", action="store_true", help="Build the termbase only")
    parser.add_argument("--train", action="store_true", help="Train the prototype")
    parser.add_argument("--translate", type=str, default="", help="Translate a single Portuguese legal sentence")
    args = parser.parse_args()

    config = Config()

    if args.demo:
        run_demo(config)
        return
    if args.build_termbase:
        build_only(config)
        return
    if args.train:
        payload = train_model(config)
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return
    if args.translate:
        translate_single(config, args.translate)
        return

    parser.print_help()


if __name__ == "__main__":
    main()
