from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List


@dataclass
class Config:
    base_dir: Path = Path(__file__).resolve().parent
    sample_dir: Path = field(init=False)
    output_dir: Path = field(init=False)

    embedding_dim: int = 64
    term_type_dim: int = 64
    max_position: int = 256
    bm25_k1: float = 1.5
    bm25_b: float = 0.75
    lsh_bits: int = 16
    lsh_seed: int = 42
    learning_rate: float = 0.08
    epochs: int = 12
    gate_strength: float = 0.35
    position_window: int = 12
    similarity_threshold: float = 0.72
    conflict_edit_distance: int = 2
    random_seed: int = 7

    source_lang: str = "pt"
    target_lang: str = "zh"

    special_tokens: Dict[str, str] = field(
        default_factory=lambda: {
            "pad": "<pad>",
            "unk": "<unk>",
            "bos": "<bos>",
            "eos": "<eos>",
            "term_start": "<term>",
            "term_end": "</term>",
        }
    )

    def __post_init__(self) -> None:
        self.sample_dir = self.base_dir / "sample_data"
        self.output_dir = self.base_dir / "outputs"
        self.output_dir.mkdir(exist_ok=True, parents=True)

    @property
    def termbase_path(self) -> Path:
        return self.sample_dir / "legal_terms_demo.json"

    @property
    def corpus_path(self) -> Path:
        return self.sample_dir / "parallel_corpus_demo.json"

    @property
    def trained_model_path(self) -> Path:
        return self.output_dir / "trained_prototype.json"

    @property
    def demo_output_path(self) -> Path:
        return self.output_dir / "demo_predictions.json"


def legal_prompt_terms() -> List[str]:
    return [
        "contrato",
        "cláusula",
        "artigo",
        "força maior",
        "confidencialidade",
        "jurisdição",
        "indenização",
        "rescisão",
        "subcontrato",
        "propriedade intelectual",
    ]
