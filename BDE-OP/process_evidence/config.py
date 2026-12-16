"""Versioned switches shared by evidence preparation, training and evaluation."""
from dataclasses import asdict, dataclass
from functools import lru_cache
import hashlib
import json
from pathlib import Path


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                    separators=(",", ":")).encode("utf-8")).hexdigest()


@lru_cache(maxsize=1)
def engine_signature():
    root = Path(__file__).resolve().parent
    return fingerprint({path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                        for path in sorted(root.glob("*.py"))})


@dataclass(frozen=True)
class EvidenceConfig:
    ontology: bool = True
    graph: bool = True
    model_context: bool = True
    uncertainty: bool = True
    multiple_mappings: bool = True
    check_explanations: bool = False
    max_candidates: int = 4
    max_alignments: int = 3
    max_states: int = 20000
    timeout_seconds: float = 3.0
    similarity_threshold: float = 0.88
    max_evidence_items: int = 12
    max_evidence_tokens: int = 384

    def __post_init__(self):
        for name in ("max_candidates", "max_alignments", "max_states",
                     "max_evidence_items", "max_evidence_tokens"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer")
        for name in ("ontology", "graph", "model_context", "uncertainty", "multiple_mappings", "check_explanations"):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"{name} must be boolean")
        if self.timeout_seconds <= 0 or not 0 < self.similarity_threshold <= 1:
            raise ValueError("Invalid search timeout or semantic threshold")

    @classmethod
    def load(cls, path):
        return cls(**json.loads(Path(path).read_text(encoding="utf-8")))

    def as_dict(self):
        return asdict(self)

    @property
    def key(self):
        return fingerprint(dict(settings=self.as_dict(), engine=engine_signature()))
