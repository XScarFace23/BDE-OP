"""Independent method fingerprints and ablation switches."""
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path

from process_evidence.config import EvidenceConfig, engine_signature as legacy_signature, fingerprint
from process_evidence.sources import compiler_signature, file_hash

ROOT = Path(__file__).resolve().parents[1]
SCHEMA_PATH = ROOT / "configs/bde_op/ontology_schema.json"


@lru_cache(maxsize=1)
def engine_signature():
    return fingerprint(dict(
        implementation={p.name: file_hash(p) for p in sorted(Path(__file__).parent.glob("*.py"))},
        execution_engine=legacy_signature(), compiler=compiler_signature(),
        ontology_schema=file_hash(SCHEMA_PATH),
    ))


@dataclass(frozen=True)
class BdeOpConfig(EvidenceConfig):
    method: str = "bde_op_v1"
    reviewed_aliases: bool = True
    local_rules: bool = True
    lexical_candidates: bool = False
    max_evidence_tokens: int = 768

    def __post_init__(self):
        super().__post_init__()
        if self.method != "bde_op_v1":
            raise ValueError("Unsupported BDE-OP method version")
        for name in ("reviewed_aliases", "local_rules", "lexical_candidates"):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"{name} must be boolean")

    def as_dict(self):
        return asdict(self)

    @property
    def key(self):
        return fingerprint(dict(settings=self.as_dict(), engine=engine_signature()))
